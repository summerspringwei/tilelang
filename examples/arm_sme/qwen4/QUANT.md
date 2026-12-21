# Four-bit GEMV for Qwen4 on Apple M4 Max

`sme-mega-q4` is an opt-in approximate decoder for Qwen4-35B-A3B-FP8. It retains the original checkpoint and [wide megakernel](MEGA.md) schedule. Use `sme-mega-wide` when you need the original precision. Model outputs can differ after prefill.

Follow the [build and model setup](README.md), then run these commands in the TileLang repository root.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD"
python -m examples.arm_sme.qwen4 --backend sme-mega-q4 --chat --max-new-tokens 128
python -m examples.arm_sme.qwen4.quant.benchmark --out /tmp/quant.json --repeats 7
```

## Current schedule

The decoder now uses [pipelined Q4 GEMV](PIPELINE.md) by default within
`sme-mega-q4`. That report compares the new and original Q4 schedules at
identical precision. The results below record the original Q4 comparison.

## Original results

All three targeted families exceeded 2× speedup in both matched replays on the M4 Max. The counting replay used 35 prompt tokens, 15 cached tokens and seven repeats. The explanation replay used 34 prompt tokens, 47 cached tokens and three repeats. Each table entry is the median across runs of the mean milliseconds per cached step. See the [per-run measurements and outputs](quant-results/comparison.json).

| Operator family | Counting, wide | Counting, Q4 | Speedup | Explanation, wide | Explanation, Q4 | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grouped routed experts | 10.418 | 3.482 | 2.99× | 10.416 | 3.511 | 2.97× |
| Linear attention projections | 7.275 | 3.337 | 2.18× | 7.262 | 3.370 | 2.15× |
| LM head and argmax | 3.684 | 1.704 | 2.16× | 3.678 | 1.722 | 2.14× |
| All other stages combined | 12.360 | 12.324 | 1.00× | 12.699 | 12.839 | 0.99× |

With stage timers disabled, median throughput rose from **29.63 to 47.95 tokens/s** for counting and **29.27 to 47.15 tokens/s** for the explanation. The benchmark interleaves both schedules and both timer modes. These are warm batch-one decode rates excluding prefill. In a separate free-running explanation, the original model emitted 66 tokens at 28.23 tokens/s and Q4 emitted 70 at 44.92 tokens/s.

| Matched prefixes | Identical top-1 predictions | Mean logit cosine similarity | Mean KL divergence from wide to Q4 (nats) |
| --- | ---: | ---: | ---: |
| Counting | 15/15 | 0.9812 | 0.000006 |
| Explanation | 43/47 | 0.9803 | 0.1535 |

Both prefill logit vectors matched exactly. Both decoders answered “Paris” and “84” on the short factual and arithmetic prompts. The free-running explanation differed in wording and length.

## Changes to the decode step

The [capture hook](quant/program.py) replaces 101 of 1,229 commands. These are the 40 grouped routed-expert MLPs, 30 merged QKVZ projections, 30 linear-attention output projections and the vocabulary projection. The small decay/beta projections and greedy argmax retain their original implementation and are included in the timings for their families. The remaining 1,128 stages, including expert selection, recurrence, full attention, shared experts and residuals, keep the original implementations.

Each step still uses two threads, 426 regions and 425 handoffs. Code generation emits 18 distinct region types instead of 17 because a projection shape previously shared with an unchanged stage now has a second implementation. The benchmark checks command labels, region lengths, worker widths, and which generated kernel sources changed.

The [packer](quant/packing.py) creates separate cached-step panels. It recovers the original K order and forms blocks of 128 weights per output channel. It maps normalized weights to 16 nonuniform signed levels and fits one FP32 scale by least squares for the selected codes. For experts the packer folds in the checkpoint's original FP8 block multiplier. Each byte contains two adjacent K codes. The 64-output panels match SME2 four-vector dot products.

The [TileLang kernels](quant/gemv.py) quantize each input block dynamically to signed INT8 and expand the four-bit weights in registers with two LUTI4 operations using ZT0. SDOT accumulates a block into INT32 in ZA. The kernel converts the partial sum to FP32 and accumulates scaled blocks in a second ZA group. For the fused expert MLP it retains the gate/up, SwiGLU and down projection inside one job with a local quantized intermediate. No token-time weight conversion buffer is allocated.

[Arm's KleidiAI packing walkthrough](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/kai_sme2_matmul_ukernel_explained/explain_with_an_example_p1/) and [QServe](https://arxiv.org/abs/2405.04532) informed the design. This implementation uses the TileLang SME2 backend and an example-specific codebook. It requires neither library at runtime.

## Weight movement and memory

| Replaced weights per cached token | Original MB | Q4 MB |
| --- | ---: | ---: |
| Routed projections for the selected experts | 1,006.88 | 534.77 |
| Linear attention QKVZ and output projections | 2,013.27 | 534.77 |
| Vocabulary projection | 1,017.12 | 270.17 |
| **Total** | **4,037.26** | **1,339.72** |

These are logical bytes of weights and scales, counting each active weight once. They exclude activations, unchanged stages, cache effects and reloads. Hardware DRAM traffic was not measured. Each new block uses 64 bytes of codes and four bytes of scale.

The original prefill weights stay in memory. The extra Q4 panels for **all** experts and selected dense layers occupy 17,917,706,240 bytes (16.69 GiB) on this model, plus a 64-byte lookup table. The one-time packing, capture and compilation took 47.3 seconds in the measured process. Build time depends on compiler caches and system load. This cost is paid at program construction, outside token timings.

## Scope and validation

The path serves one unpadded request with a 512-bit streaming vector length. It uses the same short-context budget as the original megakernel. If prompt length plus the maximum requested token count minus one exceeds 2,048, the entire request uses the existing eager implementation. Prefill, the on-disk checkpoint and the CLI default are unchanged.

The [paired benchmark](quant/benchmark.py) runs both plans on one loaded model. It checks prefill logits for exact equality and compares cached logits and top-1 predictions at the same prefixes. Teacher forcing holds the input tokens fixed. Rounding can change internal routing decisions. Separately, it saves free-running greedy output from each decoder. These checks cover a small sample and cannot establish general model quality.

The [tests](quant/test_gemv.py) exercise row-major references, zero blocks, repeated expert IDs, invalid routes, both one- and two-thread dense projections, two expert packing formats, replay determinism and long-request fallback.

```sh
python -m pytest -q examples/arm_sme/qwen4/quant
```
