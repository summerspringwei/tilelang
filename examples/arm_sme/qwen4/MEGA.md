# Qwen4 decode megakernel on Apple M4 Max

Use the [SME build and model setup](README.md), then run from the TileLang repository root.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD"
python -m examples.arm_sme.qwen4 --backend sme-mega --chat --max-new-tokens 128
python -m examples.arm_sme.qwen4.mega.benchmark --out /tmp/comparison.json --repeats 7
```

The two compact schedules share the original FP8 expert weights, BF16 dense panels, eager TileLang prefill and greedy selection. `sme-mega` minimizes dispatch overhead. `sme-mega-wide` splits more projections across the two threads. The CLI default remains `sme-mopa`.

## Measurements

On the full Qwen4-35B-A3B-FP8 checkpoint, **`sme-mega` met both one-third targets**. Counting all worker entries, the launch count was 0.13% of the previous count. The empty-body dispatch time was 24.73% of the paired baseline. The [raw report](mega-results/comparison.json) includes all samples.

| Backend | Kernel entries per cached token | Median ms/token | Median tokens/s | Greedy tokens/s |
| --- | ---: | ---: | ---: | ---: |
| `sme-native` | 1,578 | 39.14 | 25.55 | 24.13 |
| `sme-mega` | 2 | 36.38 | 27.49 | 27.11 |
| `sme-mega-wide` | 2 | 33.82 | 29.57 | 28.85 |

All three generated identical logits at 16 positions and identical token IDs on the separate 66-token greedy run. The median throughput gains were 7.6% and 15.7% respectively. The additional capture and compilation times on the loaded model were 2.67 s and 5.75 s. Compilation caches affect these startup times.

Each schedule was paired with a fresh baseline measurement. All times below are microseconds per cached token.

| Empty-body experiment | Native | Megakernel | Fraction retained |
| --- | ---: | ---: | ---: |
| Standard, dispatch only | 55.70 | 13.77 | 24.73% |
| Standard, including attention copies | 61.96 | 15.36 | 24.79% |
| Wide, dispatch only | 53.12 | 48.64 | 91.57% |
| Wide, including attention copies | 59.08 | 51.12 | 86.52% |

Choose the standard schedule for the launch and overhead targets. The wide schedule is fastest overall but misses the overhead target. The additional handoffs let both threads stream the smaller weight panels. Empty-body dispatch accounts for about 0.14% of the native decode time, so shortening dispatch alone cannot explain the full latency improvement.

## What counts as a launch

Both `sme-native` and `sme-mega` cross from Python into native code once per cached token. The difference is inside that call. These counts follow directly from the fixed captured schedule and its task extents.

* The [original replay](native/runner.cc) processes 1,229 commands. Thirty perform host copies. One lookup command invokes the TileLang wrapper 16 times. The other 1,198 each invoke it once, giving 1,214 wrapper calls. Expanding parallel tasks adds 364 worker entries, for 1,578 locally streaming kernel invocations.
* The [megakernel](mega/team.cc) executes once on the caller and once on its persistent helper. The two threads execute one compiled function with private ZA and ZT0 state. No TileLang wrapper or GCD parallel launch remains inside the step. External math routines can still cause streaming mode transitions.
* The standard schedule visits 123 regions drawn from nine distinct sequences. Each of the 122 worker handoffs joins a parallel operation before dependent serial work. The wider schedule visits 426 regions and has 425 handoffs. The number of logical commands stays at 1,229. A region is an internal switch case with inlined arithmetic.

## How fusion works

[MPK](https://arxiv.org/abs/2512.22219) describes compiling model work into a persistent kernel. [ForgeMegakernel](https://arxiv.org/abs/2609.12379) describes per-processor instruction streams and synchronization for autoregressive decode. Both target GPUs. This example uses a static schedule for the two CPU threads and retains TileLang's operator implementations.

1. [Program](native/program.py) captures a one-row execution and retains typed buffers, weights, recurrent state, KV storage and the output token. [MegaProgram](mega/program.py) chooses two tasks for grouped experts and the large dense panels. The wider schedule also splits eligible BF16 projections of at least 524,288 weights.
2. [Lowering](mega/lower.py) consumes TileLang's generated SME2 C++ and CPU wrapper, checks the entry and argument order, then turns each body into an always-inlined streaming stage. Parallel task extents become lane indices. The compiler deduplicates repeated regions and emits a constant region schedule. Only position and live KV lengths need scalar patches at each step.
3. The caller handles serial work. Release/acquire signals publish inputs and join outputs. Epoch numbers distinguish successive regions. Errors wake the helper before returning the failed command index. The team stays alive between steps and sleeps after a short polling window. KV and Q/gate copies use streaming vector loads and stores.
4. The stage bodies retain their original arithmetic, intermediate tensors and explicit accumulator initialization. Fusion removes launches and shares the streaming scope. It does not eliminate the dense weights, expert traffic or all intermediate memory accesses.

This is example-specific post-codegen fusion for the current TileLang SME2 Cython wrapper ABI. It assumes each stage initializes the architectural state that it reads. Unsupported wrapper shapes fail at model construction. A change in the backend's generated C++ format may require updating the lowering. The generated library is compiled once per program instance.

## Scope and measurement method

Use one request at a time via `Engine.run` or `Engine.generate`. The short-context path requires `prompt_tokens + max_new_tokens - 1 <= 2048` for the tested checkpoint. Requests crossing the indexer budget use the eager cache for the entire request. Prefill, direct model calls and long-context sparse attention keep their existing implementation. The optional `sme-mega-expanded` variant is covered by small-model tests only.

The [paired benchmark](mega/benchmark.py) uses one model and the same 35 prompt tokens and 15 cached inputs on every run. It checks all 16 logit vectors and predicted IDs before timing. It shuffles the order across seven trials and reports the median cached-step time, excluding loading, compilation and prefill. The separate free-running greedy check uses a different prompt.

The [dispatch probe](mega/probe.py) replaces each arithmetic body with the same streaming predicate instruction and compiler memory barrier. It retains the native typed calls, GCD dispatch, megakernel synchronization, shard selection, argument patches and one Python-to-C++ call per step. One measurement keeps the attention copies. The dispatch-only measurement zeros the copy extents for both paths. Each pair uses five warmup rounds followed by 31 alternating rounds of 100 steps. Results estimate warm launch costs with empty bodies. Real arithmetic changes cache behavior, worker overlap and the duration of waits. The measured end-to-end improvement also includes the changed task partition and copy implementation.

Run the local regression suite without the checkpoint using the command below.

```sh
python -m pytest -q examples/arm_sme/qwen4 testing/python/arm_sme \
  testing/python/target/test_tilelang_target_sme.py testing/python/jit/test_tilelang_jit_cython.py
```
