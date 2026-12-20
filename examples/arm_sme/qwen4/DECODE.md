# Qwen4 batch-one decode on the M4 Max

[Operator profile](decode-results/operators.html) · [All named operations](decode-results/README.md) · [CSV](decode-results/operators.csv) · [Paired runs](decode-results/benchmark.json) · [GEMV experiments](decode-results/gemv.json)

## What the checkpoint reads

The local Qwen4-35B-A3B-FP8 configuration has 40 MoE layers. Every layer selects 8 of its 256 routed experts for each token. It also computes one shared expert. The eight routed experts account for 3.125% of the routed pool.

| Projection in one expert | Tensor shape | Weights | Routed FP8 | Shared BF16 |
| --- | ---: | ---: | ---: | ---: |
| Gate | 512 × 2,048 | 1,048,576 | 1 MiB | 2 MiB |
| Up | 512 × 2,048 | 1,048,576 | 1 MiB | 2 MiB |
| Down | 2,048 × 512 | 1,048,576 | 1 MiB | 2 MiB |
| Total | | 3,145,728 | 3 MiB | 6 MiB |

Every routed projection also has 64 FP32 scales for 128 × 128 blocks, adding 768 bytes per routed expert. A compact layer uses 24 MiB of selected FP8 codes, 6 KiB of scales and 6 MiB of shared expert weights per token. Across 40 layers this is 1.259 GB of logical reads. The 256 × 2,048 BF16 router and 1 × 2,048 shared gate are separate from those experts.

The original dense projections, including the shared experts, total 2,315,075,584 BF16 weights per step. That is 4.630 GB, including 1.017 GB for the 248,320 × 2,048 output head alone. Add 1.007 GB of routed expert codes and scales to reach **5.637 GB** per token. Short-context attention omits 26.2 MB of indexer weights on the new path, leaving **5.611 GB**. These numbers count matrix elements from the decode trace and assume one read per active weight. They exclude embeddings, vector parameters, recurrence, KV traffic, temporaries and caching effects.

[Apple specifies 546 GB/s](https://support.apple.com/en-ie/122211) for this 16-CPU-core, 40-GPU-core M4 Max. At one complete read of those weights per token the original compact model would reach about 97 tokens/s at that rate. The new short path would need about 561 GB/s for 100 tokens/s from projection weights alone. These are conditional bandwidth estimates. The CPU shares the memory system and cannot assume full system bandwidth. The vocabulary GEMV sweep reached 285 GB/s of logical weight throughput. The original one-task [SME streaming benchmark](m4-max-operators/calibration.json) measured 134 GB/s. Neither measures hardware DRAM counters.

## Full-model comparison

| Expert format and schedule | Prefill (tokens/s) | Decode (tokens/s) | Decode (ms/token) | Peak RSS (GiB) | Mean logit cosine vs. compact baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FP8 baseline](decode-results/baseline-sme-mopa.json) | 70.64 | 11.52 | 86.77 | 61.38 | 1.0000 |
| [FP8 optimized](decode-results/sme-mopa.json) | 68.08 | 15.67 | 63.80 | 61.37 | 0.9922 |
| [BF16 baseline](decode-results/baseline-sme-mopa-expanded.json) | 81.97 | 12.69 | 78.78 | 92.76 | 0.9853 |
| [BF16 optimized](decode-results/sme-mopa-expanded.json) | 81.33 | 16.70 | 59.88 | 92.87 | 0.9864 |

Decode improved **36.0%** for compact FP8 and **31.6%** for expanded BF16. Compact prefill was 3.6% slower in this run. Expanded prefill was 0.8% slower. The compact path keeps the original FP8 expert representation and uses 31.5 GiB less peak process memory than the expanded path.

The benchmark uses the 128 GB Mac Studio, four PyTorch threads, one unpadded sequence, the same 35-token formatted prompt and 15 cached inputs. Each run starts a new process and warms it before three uninstrumented replays followed by three separately profiled replays. Each replay starts a new cache. Rates use the median phase time. Tokenization, JIT, weight packing at load and console output are excluded. The first prediction counts as prefill. Prepacked output-head weights are also used for that first prediction. Repeated timings are in the JSON. Small differences in prefill vary across runs.

## Operator timings

Median milliseconds per token summed over layers, from separate instrumented replays. The lookup tables include kernel dispatch and in-kernel weight conversion. Python between operators, some nonlinearities, routing, data preparation and cache operations are outside individual kernel timings. Subtracting the sum of operator medians from uninstrumented time only approximates that gap.

| Operator | FP8 original | FP8 optimized | BF16 original | BF16 optimized |
| --- | ---: | ---: | ---: | ---: |
| `mlp.experts.gate_up` | 14.99 | 8.47 | 9.90 | 7.04 |
| `mlp.experts.down` | 7.96 | 4.93 | 5.46 | 4.35 |
| `linear_attn.in_proj_qkvz` | 10.05 | 6.42 | 10.06 | 6.48 |
| `linear_attn.out_proj` | 3.70 | 2.79 | 3.70 | 2.80 |
| `lm_head` | 6.48 | 3.67 | 6.47 | 3.69 |
| `self_attn.q_proj` | 2.30 | 1.54 | 2.30 | 1.54 |
| `linear_attn.gated_delta` | 3.50 | 3.47 | 3.49 | 3.47 |
| `linear_attn.conv_silu` | 2.10 | 1.11 | 2.05 | 1.07 |
| `self_attn.QK` | 1.64 | 0.36 | 1.66 | 0.35 |
| `self_attn.AV` | 0.41 | 0.47 | 0.41 | 0.47 |

## Changes and ablations

- The [FP8 expert kernel](decode.py) widens interleaved codes in registers and computes an FP16 DOT into an FP32 ZA group. At the end of each 128-wide reduction block, indexed FP32 MLA applies the scale and accumulates in another ZA group. Only the block accumulator is cleared. The scaled sum stays in ZA until the final store. This removes intermediate FP32 loads and stores between scale blocks.
- The unrolled load schedule issues four independent code loads before their dependent shifts, masks and DOTs. L2 prefetches look ahead by 16 K elements, clamped to a valid panel. The table isolates each change with two tasks using synthetic packed weights and a rotation through 128 experts. It reports the median of nine sweeps in microseconds per eight-expert call.

| Schedule | Gate/up (µs) | Down (µs) |
| --- | ---: | ---: |
| Original DOT with two tasks | 346.4 | 203.5 |
| ZA block accumulation with MLA | 328.0 | 177.4 |
| Plus pipelined loads | 317.7 | 171.5 |
| Plus prefetch | 312.8 | 169.0 |

- Eight tasks were fastest in isolated expert tests. Whole-model tuning favored two tasks on the large per-layer GEMVs and routed experts. The vocabulary projection uses four tasks. Small BF16 GEMVs keep their single-task schedule.
- The alternative BF16 widening MLA layout interleaves 128 outputs and stages two vectors. For the vocabulary projection, four tasks with prefetch took 3.63 ms versus 3.68 ms for four-task DOT and 6.17 ms for PyTorch. DOT shares the prefill packing and avoids a second layout. The alternative remains available in the benchmark. The FP8 expert path uses MLA in production.
- The convolution kernel loads the four cached taps, shifts in the new sample, updates the cache in place and computes the FP32 convolution. SiLU follows in PyTorch. Unsupported cache configurations retain the Transformers update.
- For a single unpadded request the engine checks the maximum possible cached length before the first step. If all keys fit the indexer's 2,048-token budget, every key is visible during decode. The engine bypasses selection for cached steps and folds query groups into the matrix row dimension to share keys and values. Longer requests maintain indexer history from the beginning. Prompt processing keeps the original indexer. The [operator table](decode-results/README.md) marks skipped rows with a dash. It uses bandwidth-only estimates where a parallel arithmetic reference is unavailable.

## Correctness and reproduction

All four runs matched the reference top prediction at 16 of 16 positions. Logits differ with changes in rounding and reduction order. Synthetic tests compare the new FP8 kernel to the old kernel exactly, check cache updates, and verify the attention shortcut at and beyond a test budget. The [independent compact generations](decode-results/generation.json) include a longer answer with 127 cached steps at 14.49 tokens/s. These are short-context results for one request. No long-context throughput or broad quality equivalence is implied.

Run from the repository root with the [configured environment](README.md#run). The CLI uses the new schedule by default. Use `--baseline-decode` to select the original MOPA implementation.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD"
D=examples/arm_sme/qwen4
R=/tmp/qwen4-decode
mkdir -p "$R"
python -m pytest -q "$D" testing/python/arm_sme testing/python/target/test_tilelang_target_sme.py
python -m examples.arm_sme.qwen4.bench_decode --out "$R/gemv.json"
python -m examples.arm_sme.qwen4.benchmark --backends sme-mopa sme-mopa-expanded \
    --compare-decode --threads 4 --tokens 16 --repeats 3 --out "$R/benchmark.json" --profiles "$R"
python -m examples.arm_sme.qwen4.profile_report "$D/m4-max-operators/calibration.json" \
    "$R/sme-mopa.json" "$R/sme-mopa-expanded.json" --panels "$D/mopa-results/panels.json" --out "$R"
```

