# Qwen4 MOPA on M4 Max

These measurements describe the initial MOPA implementation. The [new decode kernels and measurements](DECODE.md) are enabled by default.

[All fused operator rates](mopa-results/README.md) · [Interactive profile](mopa-results/operators.html) · [CSV](mopa-results/operators.csv) · [Full-model samples](mopa-results/benchmark.json) · [GEMM samples](mopa-results/panels.json)

## Results on the FP8 checkpoint

One text request on the 128 GB Mac Studio, with four PyTorch threads and up to four concurrent SME tasks. The 35-token prompt is the formatted counting task in the benchmark JSON. Prefill produces the first prediction. The next 15 cached single-token calls form decode. Each backend ran in a fresh process. After one warmup with logit collection, three uninstrumented replays used identical token IDs and fresh caches. The rates below use median duration and include packing of activations, routing, cache updates, model calls and argmax. They exclude model load, compilation, tokenization and printing.

| Backend | Load (s) | Prefill (ms) | Prefill (tokens/s) | Decode (tokens/s) | Peak RSS (GiB) | Mean logit cosine vs. sme |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`sme`](mopa-results/sme.json) | 17.92 | 1557.7 | 22.47 | 10.00 | 61.38 | 1.0000 |
| [`sme-mopa`](mopa-results/sme-mopa.json) | 23.56 | 495.3 | 70.66 | 11.68 | 61.38 | 0.9838 |
| [`sme-expanded`](mopa-results/sme-expanded.json) | 33.56 | 1463.6 | 23.91 | 11.70 | 92.81 | 0.9811 |
| [`sme-mopa-expanded`](mopa-results/sme-mopa-expanded.json) | 32.63 | 425.7 | 82.21 | 12.79 | 92.79 | 0.9846 |

With compact weights, prefill improved **3.14×** and decode **1.17×**. With expanded weights, prefill improved **3.44×** and decode **1.09×**. Expanded MOPA used 31.4 GiB more peak RSS than compact MOPA.

The CLI and Engine use `sme-mopa` by default to limit the memory required for expanded weights. On this machine use `--backend sme-mopa-expanded` for maximum throughput when memory permits. Both read the FP8 checkpoint. The [thread sweep](mopa-results/threads.json) records three pairs of prefill seconds and decode tokens/s after warmup at each setting. Four PyTorch threads worked well. This setting is independent of the number of tasks in a parallel SME kernel.

## From box stencil to GEMM

The [ZAStencil radius-five box kernel](https://github.com/summerspringwei/ZAStencil/blob/d7f6c9614bb961dcfa51a4d066887f3944b281fd/src/box2d_r5_fp32.c#L186-L250) and [TileLang box stencil](../zastencil.py) reuse one operand across four independent outer products. The stencil rotates its spatial window. A matrix product instead advances through adjacent pairs along K.

- [Dense prefill](mopa.py) packs weights once at load time. A horizontal write and vertical read of ZA transpose pairs of activations. One activation vector and a grouped load of four weight vectors feed four 16 × 16 FP32 ZA tiles. Two K pairs are unrolled. Each 16 × 64 result stays in ZA for the reduction. The epilogue reads groups of rows, narrows directly to BF16 and stores them without writing an intermediate FP32 matrix.
- [Projection fusion](optimized.py) concatenates the weights for QKV and Z, A and B, and shared gate and up. Each pair shares one input and one projection call. Routed gate and up also use one projection. The SiLU and gating operations still run in PyTorch. The code keeps the original linear-attention projections available for Transformers fallback.
- [Expert scheduling](optimized.py) groups routes by expert for prompts of at least eight tokens, assigns groups of up to 16 rows to a panel and restores router order after the down projection. Each projection uses one launch per layer. The compact layout interleaves FP8 half-panels so signed widening shifts and masks expand finite E4M3FN values in registers. FP16 MOPA accumulates into FP32 within each 128-wide K block. The rescaling step uses an FP32 output buffer across blocks because scales differ. The expanded path converts weights once to BF16 and accumulates the full K dimension in ZA.
- **Decode** has one useful row per token. Filling a 16-row outer product for that row wastes 15 rows. Indexed DOT handles routed experts and selected small BF16 projections. Large dense single-row products, attention score and value products, and the vocabulary projection use PyTorch. The checkpoint's FP8 codes are decoded in software.
- [Linear attention](kernels.py) traverses a sequence per state panel and partitions independent heads. It fuses the rank-one state update with the query projection and replaces one launch per token with one per linear-attention layer during prefill. The [convolution](delta.py) accumulates taps in FP32 without materializing a time-by-tap product tensor.
- [Host dispatch](../../../tilelang/arm_sme/launch.py) partitions disjoint work before entering streaming mode. Each task owns its ZA state. Large dense panels split output columns. Routed kernels split panel groups. Aggregate throughput includes parallel execution and the effects of all of the scheduling and fusion changes together.

## Where 2,000 GFLOP/s applies

The register-only kernel checks all 1,024 accumulators per task. Best BF16 MOPA reached **2,006 GFLOP/s** with one task and **3,917** in aggregate with four. FP16 reached **2,007** and **3,919**. These are measured instruction rates. The earlier indexed DOT calibration describes a different instruction mix.

Median useful BF16 GFLOP/s for the fused linear-attention projection with K = 2,048 and N = 12,288 follow. The standalone test uses random weights of the model shape. Each timing has three warmups and nine samples of five calls. Both columns use weights packed at load. The second variant includes activation packing and output allocation.

| Rows | One task packed | One including packing | Four packed | Four including packing |
| ---: | ---: | ---: | ---: | ---: |
| 35 | 1,287 | 1,306 | 2,632 | 2,521 |
| 128 | 1,924 | 1,834 | 3,814 | 3,409 |
| 256 | 1,957 | 1,867 | 3,880 | 3,465 |

The two variants were timed separately. Small inversions are measurement variation. The 35-row case occupies 48 physical rows. All rates use 2 × **useful** rows × K × N and exclude padded rows. The minimum row cosine against FP32 reference products across all 30 shape and worker tests exceeded 0.99999.

## Operator comparison

Median useful GFLOP/s on the matched model replays follow. The two left columns compare compact weights and the two right columns compare expanded weights.

| Phase and operator | Original | MOPA backend | Original expanded | MOPA expanded |
| --- | ---: | ---: | ---: | ---: |
| Prefill `linear_attn.in_proj_qkvz` | 164.7 | 2,287.4 | 169.9 | 2,276.9 |
| Prefill `linear_attn.out_proj` | 163.0 | 1,993.9 | 177.3 | 1,929.1 |
| Prefill `self_attn.q_proj` | 164.2 | 2,215.5 | 173.4 | 2,163.7 |
| Prefill `mlp.experts.gate_up` | 143.3 | 413.9 | 157.2 | 639.7 |
| Prefill `mlp.experts.down` | 140.7 | 417.6 | 171.0 | 550.8 |
| Prefill `linear_attn.gated_delta` | 40.5 | 101.1 | 39.9 | 100.5 |
| Decode `linear_attn.in_proj_qkvz` | 141.6 | 150.4 | 147.4 | 150.3 |
| Decode `linear_attn.out_proj` | 136.4 | 136.5 | 142.7 | 136.3 |
| Decode `self_attn.q_proj` | 145.9 | 146.4 | 152.6 | 146.4 |
| Decode `mlp.experts.gate_up` | 61.3 | 89.5 | 137.5 | 136.4 |
| Decode `mlp.experts.down` | 58.8 | 84.8 | 117.5 | 122.8 |
| Decode `linear_attn.gated_delta` | 31.6 | 31.7 | 31.0 | 31.6 |

For the old split QKV and Z, the combined rate uses total work divided by the sum of median times. The profile measures three separate instrumented replays. Each row aggregates all layers for that operator and phase. SME kernel times include dispatch and in-kernel conversion. Activation packing, route sorting and Python between calls appear in the full-model times. Operator times and full-model times therefore cover different work.

The [modeling conventions](PROFILING.md) apply with these changes. MOPA uses a measured FP16 or BF16 arithmetic reference at the scheduled task count. The multi-task gated recurrence has no matched compute calibration. Its reference uses only modeled bandwidth. The local read comparison still uses the single-thread SME sweep. The bandwidth model counts packed input and output storage, one weight read per dense matrix or scheduled expert panel, and compact scales. It omits extra traffic for FP32 partial sums, cache lines and reuse across calls. The 546 GB/s system bandwidth estimate is an optimistic reference. Peak instruction rates cannot predict single-row decode or sparse routing throughput on their own.

## Checks and reproduction

The four runs had identical inputs, continuations and useful work counts of 202.206 GFLOP for prefill and 101.511 GFLOP across 15 decode calls for the named operators. All matched the original compact backend's top prediction at 16 of 16 positions. Minimum logit cosines were 0.9012 for compact MOPA and 0.9296 for expanded MOPA. Changed rounding and accumulation order affect logits. These checks cover a single short replay and [four independent compact generations](mopa-results/smoke.json). Long-context speed and general model quality remain unverified.

The local suite passed 118 tests, including panel tails, every finite FP8 code, multi-block scales, repeated experts, parallel worker errors, recurrence state equivalence, and synthetic checkpoint inference.

Run from the TileLang checkout with the [example environment](README.md#run) and downloaded model. Run each command separately so CPU loads do not overlap.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD"
D=examples/arm_sme/qwen4
R=/tmp/qwen4-mopa
mkdir -p "$R"
python -m pytest -q "$D" testing/python/arm_sme testing/python/target/test_tilelang_target_sme.py
python -m examples.arm_sme.qwen4.bench_mopa --out "$R/panels.json"
python -m examples.arm_sme.qwen4.benchmark --baseline-decode --backends sme sme-mopa sme-expanded sme-mopa-expanded \
    --threads 4 --tokens 16 --repeats 3 --out "$R/benchmark.json" --profiles "$R"
python -m examples.arm_sme.qwen4.profile_report "$D/m4-max-operators/calibration.json" \
    "$R/sme-mopa.json" "$R/sme-mopa-expanded.json" --panels "$R/panels.json" --out "$R"
```

Use [calibrate.py](calibrate.py) to refresh the indexed DOT, PyTorch and bandwidth references on another machine. The kernels require SME2 with 512-bit streaming vectors.

