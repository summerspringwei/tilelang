# Persistent Qwen4 decode on Apple M4 Max

Use `sme-native` with the existing FP8 checkpoint. The decode program keeps the BF16 dense weights and the compact routed FP8 panels. No extra checkpoint conversion is required. Follow the [build and environment instructions](README.md) first.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD"
python -m examples.arm_sme.qwen4 --backend sme-native --chat --max-new-tokens 128
```

The CLI and `Engine.generate` use one CPU request at a time. The native path requires an SME2 build with a 512-bit streaming vector length, the Cython adapter and a C++17 compiler. It uses the original TileLang prefill and a prebound C++ program for cached tokens. Direct `model.forward` remains available for eager execution.

## Execution boundaries

1. During initialization, [Program](native/program.py) runs the existing fused model on a single row to record shapes, buffers and TileLang calls. It retains the kernels, weights, views and scratch tensors for the lifetime of the program. It checks tensor placement, dtype, shape and contiguity before binding the C entry points. The generated [host loop](native/runner.cc) dispatches by typed signature, including the int32 dynamic dimensions.
2. At the start of a request, prefill fills the regular cache. The initial recurrent state, convolution rings, lexical history and KV prefixes are copied into persistent buffers. Prefill timings include this reset. Token positions and valid attention lengths are updated in the native loop. The model reads the requested n-gram shards at run time.
3. Each cached step takes a token ID and returns the selected token through a single host call. The logits buffer is reused. The loop appends one row per KV cache instead of concatenating the prefix. The Python generation loop still handles stop tokens, optional score collection, tokenization and streaming. The kernel workers still use libdispatch. A persistent program does not keep a CPU in streaming mode between kernels.
4. A request uses this path when `prompt_tokens + max_new_tokens - 1 <= 2048`. The bound is derived from this checkpoint's indexer budget. The engine chooses the eager fused path for the entire request if it could cross that boundary, preserving the index keys needed for sparse attention. One-token generation needs prefill alone. `sme-native-expanded` uses the same native loop with separate BF16 expert projections.

## Grouped MoE GEMV

Originally, the eight selected experts already shared one gate/up launch and one down launch per layer. The [grouped kernel](native/experts.py) assigns a complete expert MLP to each worker, reading the shared input directly. One launch now covers input conversion, gate/up, SwiGLU and down. Each worker keeps its own converted input and hidden vector. The routed results are still combined with the shared expert by the existing weighted reduction. Prompt processing continues to use grouped MOPA.

The shipping schedule uses eight tasks, two independent packed loads per pipeline stage and L2 prefetching 16 K elements ahead. Each 128-wide scale block accumulates via FP16 DOT into an FP32 ZA group. FP32 MLA applies the scale and accumulates across blocks in a second ZA group. The vector router ranks the BF16 scores using integer keys that prefer the smaller expert ID on ties. It normalizes the selected scores with the original floating-point order.

### Isolated schedule sweep

[All 36 schedules](native-results/gemv.json) use eight routes per call and 128 synthetic experts. Each timed sweep visits all experts in groups of eight. The 384 MiB weight set is reused over 11 shuffled timing rounds. Times include the Python calls to each kernel in this microbenchmark. Logical bandwidth counts the 24 MiB of selected FP8 codes once. The full-model measurements below use native dispatch.

| Schedule | Median µs per eight routes | Logical GB/s |
| --- | ---: | ---: |
| Separate stages, 2 tasks | 488.84 | 51.48 |
| Separate stages, 8 tasks | 395.65 | 63.61 |
| Grouped DOT, 8 tasks, prefetch 16, pipeline depth 2 | 353.03 | 71.28 |
| Grouped DOT, 8 tasks, prefetch 64, pipeline depth 4 | 351.83 | 71.53 |
| Grouped widening MLA, 8 tasks, prefetch 16, pipeline depth 4 | 351.73 | 71.55 |

The experimental widening MLA layout interleaves 128 output channels. Its best timing was within 0.1% of the fastest grouped DOT timing. It needs different packing and changes the FP32 accumulation order. The initial elementwise test failed for 19 of 16,384 values on one batch. The sweep records the maximum absolute difference and relative L2 error per route. The largest relative L2 difference was 0.068%. Every DOT variant matched the separate kernels exactly. The default therefore reuses the DOT panels from prefill.

## Results on the 128 GB M4 Max

The [matched replay](native-results/comparison.json) loads Qwen4-35B-A3B-FP8 once, warms all variants, and interleaves five timed rounds using a fixed random seed. All variants use the same weights, prompt, and continuation. Each run starts a fresh request. The 35-token prefill includes prediction one. The remaining 15 single-token steps count as decode. Timers include greedy selection, and exclude JIT, loading, tokenization, printing and scoring. PyTorch uses four threads. The SME task count is selected separately per operation.

| Execution path | Prefill ms | Decode ms/token | Tokens/s |
| --- | ---: | ---: | ---: |
| Eager TileLang, `sme-fused` | 543.07 | 62.90 | 15.90 |
| Native replay with original expert stages | 538.54 | 43.56 | 22.95 |
| Native plus grouped experts | 538.87 | 41.99 | 23.82 |
| Native plus grouped experts and vector router, `sme-native` | 544.44 | 39.16 | 25.53 |

Native replay accounts for 19.33 ms/token of the reduction. This includes buffer reuse, removing Python model traversal and framework calls, replacing cache concatenations and bypassing the unnecessary short-context indexer. Grouped experts saved a further 1.58 ms/token and the router saved 2.82 ms/token. Overall decode throughput rose 60.6%. Prefill was essentially unchanged.

All 16 logit vectors and selected tokens matched the eager fused path exactly. [Three additional greedy requests](native-results/generation.json) produced identical token IDs. The longest, a 66-token explanation, reached 25.22 tokens/s versus 14.66 eager. These tests cover a small set of prompts, with the same expert precision and model settings. The broader model-quality and long-context caveats from [the fused report](FUSED.md) still apply.

## Dispatch and allocation costs

[Per-operation CSV](native-results/dispatch.csv) · [Raw dispatch profile](native-results/dispatch.json) · [Native timings CSV](native-results/native.csv)

The [profiler](native/profile.py) traces one cached step after the 35-token prompt. It groups repeated calls by operation, source site and argument shapes. Each of the 226 rows includes a call count and timings. Two complementary methods measure dispatch.

- **Real calls.** Seven separate replays time the outer TileLang call and subtract the time inside the ctypes call. The sum of per-row medians is 10.47 ms/token for 1,344 calls. This measures validation and argument setup in context and includes instrumentation overhead. It excludes the ctypes call itself, the kernel and its native task launch.
- **Isolated calls.** The profiler substitutes empty C functions with matching signatures and replays each argument set 100 times in each of seven rounds. The summed estimate was 6.96 ms/token with validation, or 2.40 ms with tensor checks bypassed. The native path validates static tensors when binding the plan. The same isolated method measured 0.79 ms for 1,609 explicit allocation calls, 1.32 ms for 6,186 other host operations, and 0.032 ms for 60 copies or concatenations. Allocation timings include factory calls with a warmed allocator. They do not measure first-touch costs or the lifetime of every temporary.

These measurements overlap. They should not be added together or used as a direct estimate of the entire speedup. The two dispatch figures differ because isolated tight loops and instrumented model execution have different cache, scheduling and timing costs. Native cached steps use one Python-to-C++ call and 1,229 recorded commands, including KV appends and host-side shard selection. Tests verify that no PyTorch operation runs inside a native step. The plan still invokes individual TileLang kernels internally.

| Selected eager operation | Calls/token | Observed dispatch µs/call | Dispatch µs/token |
| --- | ---: | ---: | ---: |
| Stream mix | 81 | 7.60 | 615.6 |
| Residual injection | 80 | 7.23 | 578.2 |
| Expert gate/up | 40 | 11.99 | 479.5 |
| Expert down | 40 | 11.78 | 471.3 |
| Expert output reduction | 40 | 11.07 | 442.6 |
| Routing | 40 | 10.39 | 415.7 |
| Recurrent input preparation | 30 | 13.61 | 408.3 |

[The native profile](native-results/native.json) times complete commands in separate instrumented runs. The grouped expert kernel consumed 9.60 ms/token. [Separate gate/up and down](native-results/native_split.json) consumed 7.70 and 4.29 ms/token before gather and SwiGLU. Routing dropped from [2.84 ms/token](native-results/native_grouped.json) to 0.099 ms/token. Individual stage deltas can differ from the end-to-end measurements due to the timing instrumentation and shared memory system.

## Reproduce

Run from the repository root. The full-model script checks every logit before timing and records predictions, samples, stage profiles and free generation. The synthetic sweep and tests do not require the checkpoint. Run the profilers in an isolated process because they temporarily intercept the Python and ctypes call boundaries.

```sh
python -m pytest -q examples/arm_sme/qwen4/native
python -m examples.arm_sme.qwen4.native.benchmark --out /tmp/native-report --repeats 5
python -m examples.arm_sme.qwen4.native.bench_experts --out /tmp/native-report/gemv.json
python -m examples.arm_sme.qwen4.native.export /tmp/native-report
```
