# Qwen4 CPU operator measurements on the M4 Max

For the current kernels, see the [decode results](DECODE.md), [MOPA counting conventions](MOPA.md) and [fused operators](decode-results/README.md). This page describes the original indexed DOT runs.

[Interactive results](m4-max-operators/operators.html) · [All 49 named operators](m4-max-operators/README.md) · [CSV with raw samples](m4-max-operators/operators.csv)

The 40-layer text model ran with one request on the 128 GB M4 Max. Both backends consumed the same FP8 checkpoint, 35 prompt tokens and 15 cached decode inputs. Each generated the same 16 top predictions as the saved continuation. The hidden-state and vocabulary dimensions were 2,048 and 248,320. The only application input was “Count from one to twenty in digits, separated by commas.” The chat template accounts for the rest of the prompt.

## Findings

- For compact FP8, the two routed projections together took about 496 ms per prefill and 500 ms for 15 decode steps. Expanded BF16 took about 432 ms and 223 ms respectively. These are sums of operator medians. Expanding at load took about 31 GiB more peak resident memory in the [original benchmark](README.md#mac-studio-results).
- In the compact prefill, the best gate/up rate rose from 63.77 GFLOP/s for one row to 120.98 for two and 245.29 for four rows sharing an expert weight panel. The best down rates were 62.89, 118.26 and 239.72. These are observed routing groups with differing sizes and cache histories. They provide evidence that reusing expanded weights matters.
- Expanded gate/up reached 141.46 GFLOP/s in decode versus 61.44 for compact. It reads roughly twice as many weight bytes per route. The faster path avoids in-register FP8 expansion and per-block rescaling. A bandwidth-only estimate misses those costs. Isolating each cost would require additional ablation runs.
- The gated delta update reached about 40 GFLOP/s during prefill and 31 in decode. Its update and query projection touch the same FP32 state a second time. Optimizing state traffic and launch frequency is worth testing. The measurements alone do not establish which resource limits that kernel.

## What was timed

The profiler uses a monotonic nanosecond timer around synchronous CPU calls. It warms the model and JIT, times three uninstrumented replays, then times three instrumented replays. Each replay starts with a fresh cache. Prefill predicts the first token. Decode advances the cache one token at a time through key lengths 36 to 50. All layers that perform the same operation contribute to one row in each phase. Best equals FLOPs divided by the shortest **total operator time in one complete phase**. Median uses the median phase total. No per-call maxima are combined. The results describe a short fixed workload.

- SME2 timers include TileLang kernel dispatch and in-kernel conversion. Input preparation, sorting expert assignments, external casts, cache management, and Python between launches are outside those kernel times. Combined gate and up launch as one kernel. The compact subgroup rows partition those same launches.
- PyTorch projections use functional linear timings including the router. The dense projections wrapped by DenseDecode run in PyTorch during prefill and call SME2 directly for a single decode row. Attention score and value products use separate matmul timers. The normalization, convolution, rotary and embedding rows use function timings. Uninstrumented code and mixed Python work explain the gap between summed operator times and phase duration.
- The optional ATen view comes from three additional replays with a PyTorch dispatch mode. It groups by overload and result dtype, including elementwise operations, reductions, indexing, conversions, memory movement and bookkeeping. It excludes native SME arithmetic. Small operations are sensitive to dispatch overhead. ATen and named rows overlap and must be analyzed separately. In this run the independent linear and matmul FLOPs matched the named PyTorch rows in all four comparisons.
- Each benchmark uses four PyTorch threads and one issuing CPU thread per TileLang launch. The GPU is idle from the engine's perspective. Library scheduling and system activity can vary. Per-operator maxima need not occur in the same replay. Model loading, text decoding and JIT compilation are excluded from operator timings.

## FLOP counts

An FMA counts as two FLOPs. All rates use decimal GFLOP/s. They are useful mathematical work over measured time, without hardware instruction counters.

| Operation | Work counted |
| --- | --- |
| Matrix product, including attention | 2 × batch × M × N × K, including the positions computed before masking. Projections flatten leading token dimensions. |
| Routed experts | 8 selected routes per token per layer, each with a fused 2048 → 1024 gate/up and 512 → 2048 down. No credit for unselected experts, casts, or scale application. |
| Gated delta | H × (7D² + 3D) per token per layer. Key projection, state scaling, rank-one update and query projection contribute 2, 1, 2 and 2 per state element. The residual and beta add 3 per output. H = 32 and D = 128. |
| Depthwise convolution | Two per filter tap per output. Timing includes SiLU. |
| RMSNorm | Four per value plus two per normalization group and the weight offset for ungated RMSNorm. Gated RMSNorm includes the gate multiplication. Activation functions are omitted in these composite rows. |
| RoPE | Two multiplies and one addition per rotated element. |
| N-gram lookup | One multiply per selected embedding element. Ordinary token lookup has no arithmetic score. |
| ATen arithmetic | One per basic element operation, including transcendental evaluations, and one fewer addition than inputs per reduction group. Mean includes division. Per element, sigmoid counts four, SiLU five and softplus three. Softmax counts 4N − 1 per row. These are operation-count conventions, independent of the underlying implementation. |

Blank rates indicate no meaningful or assigned floating-point work, including data movement, comparisons, integer operations and indexing. Their time and call counts are retained.

## Theoretical bandwidth and measured compute references

[Apple specifies 546 GB/s](https://support.apple.com/en-ie/122211) for this 16-CPU-core, 40-GPU-core configuration. That bandwidth is shared across the system. Apple gives no per-operator CPU GFLOP/s guarantee. The report distinguishes three estimates.

1. **DRAM** is a theoretical bandwidth-only rate of 546 × FLOPs / modeled bytes. It assumes ideal streaming at full system bandwidth.
2. **Compute** is a local microbenchmark reference. **Model** takes the smaller of DRAM and Compute. Where no comparable arithmetic kernel exists, Model lists only the DRAM estimate. Best / model is a percentage of this estimate.
3. **Local** substitutes a measured CPU streaming read rate for 546 GB/s and applies the same compute cap when available. This gives another reference for the issuing thread configuration.

The [calibration file](m4-max-operators/calibration.json) records nine trials per case after three warmups. The SME tests keep operands in registers, cycling among eight ZA groups with indexed four-vector FP16 or BF16 dots, or FP32 MLA. A 512-bit streaming vector holds 16 FP32 lanes. Each instruction updates 64 accumulators at 256 FLOPs per dot or 128 per MLA. The kernels verify all accumulator results. These rates describe the instructions used here. The model does not use outer-product MOPA for these operators. The FP8 kernel uses FP16 dot as its arithmetic reference. The recurrent kernel uses FP32 MLA as a proxy for its mix of instructions.

PyTorch uses the fastest sample across six transposed-weight matrix products per dtype. The 512 MiB read sweeps use grouped loads and ZA accumulation for SME and a float sum for PyTorch. These references depend on shape, library path, cache behavior, frequency and scheduling. A measured row can exceed a reference. For example the expanded run's prefill QKV projection reached 184.39 GFLOP/s against a standalone BF16 benchmark of 165.94. This illustrates the limits of using one calibrated rate to predict every shape.

Modeled bytes are logical tensor reads and writes. Matrix rows include inputs, weights and outputs. SME rows include FP32 output stores and route IDs. The compact expert weights include one byte per code and a four-byte scale per 128 × 128 block, read once per scheduled group. Expanded experts read two bytes per weight per route. The state update counts a state read and write, plus its vector inputs and output. The second state traversal assumes reuse. Convolution counts input history including the filter span, weights and output. Embedding traffic uses selected rows only. ATen arithmetic uses tensor inputs and outputs. The model omits cache lines, transient workspaces, extra passes and cross-call reuse. The theoretical rates are conditional estimates, not hardware-counter readings.

## Reproduce

Run from the TileLang root using the [configured environment](README.md#run). The profiling hooks temporarily replace Python call sites. Use an isolated process without concurrent inference. Each of the two model processes exits before the next command.

```sh
export PYTHONPATH="$PWD"
R=/tmp/qwen4-ops
mkdir -p "$R"
python -m examples.arm_sme.qwen4.calibrate --out "$R/calibration.json"
python -m examples.arm_sme.qwen4.profile_ops --backend sme --aten --out "$R/compact.json"
python -m examples.arm_sme.qwen4.profile_ops --backend sme-expanded --aten --teacher "$R/compact.json" --out "$R/expanded.json"
python -m examples.arm_sme.qwen4.profile_report "$R/calibration.json" "$R/compact.json" "$R/expanded.json" --out "$R"
python -m pytest -q examples/arm_sme/qwen4/test_profile_ops.py
```

See [compact raw data](m4-max-operators/compact.json) and [expanded raw data](m4-max-operators/expanded.json) for token IDs, predictions, uninstrumented durations and per-operator samples. The HTML file opens offline. The CSV can also be regenerated from these three JSON files.
