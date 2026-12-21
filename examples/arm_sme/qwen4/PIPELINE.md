# Pipelined Q4 GEMV on Apple M4 Max

The default schedule inside `sme-mega-q4` now overlaps future weight fetches
with expansion and dot products on the current panel. On the counting replay
it reached **54.44 tokens/s**, up from **47.92** with the same Q4 data.
The best individual projection reached **245.2 GB/s**, or **86.3%** of the
requested 284 GB/s CPU reference. That reference is a [streaming read
rate](../BANDWIDTH.md). All figures below count logical weight and scale bytes
per cached step. No DRAM counters were collected.

## Matched model measurements

The [raw timings](quant-results/pipeline.json) use Qwen4-35B-A3B-FP8 on a
16-core M4 Max Mac Studio, 128 GiB, PyTorch 2.16.0, Apple Clang 21. The
[benchmark](quant/bench_pipeline.py) replays the [saved input and teacher
tokens](quant-results/comparison.json) in randomized order, with five runs
per variant and prompt for timing and another five for profiling. The two
variants share the packed weights. The recorded run rebound the optimized
kernels to a copy of the original Q4 command table in the loaded model.
The standalone command below captures both plans with a shared panel cache
and uses the same comparison routine. Each rate uses the median across runs.
The two schedules produced bitwise identical logits at prefill and all 62
cached positions in the two matched replays. This comparison isolates the
schedule change within Q4. The [original quantization error](QUANT.md)
relative to the higher-precision model still applies.

| Counting replay, 15 cached tokens | MB/token | Old ms | New ms | Old GB/s | New GB/s | % of 284 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear attention QKVZ | 401.08 | 2.431 | 1.682 | 165.0 | 238.4 | 83.9% |
| Linear attention output | 133.69 | 0.839 | 0.609 | 159.3 | 219.6 | 77.3% |
| Grouped routed experts | 534.77 | 3.468 | 2.559 | 154.2 | 209.0 | 73.6% |
| Vocabulary GEMV | 270.17 | 1.630 | 1.102 | 165.7 | 245.2 | 86.3% |

The expert times include activation quantization, gate and up GEMV, SwiGLU
and down GEMV for the selected experts. The vocabulary row excludes argmax.
The comparable family totals below also include argmax and the unchanged
small BF16 decay/beta projections. They count 1,347,584,000 bytes per token
and use the median of the sum of family times within each run.

| Replay | Family GB/s before → after | Decode tokens/s before → after | Decode gain |
| --- | ---: | ---: | ---: |
| Counting, 15 cached tokens | 158.30 → 221.40 | 47.92 → 54.44 | 13.6% |
| Explanation, 47 cached tokens | 158.37 → 220.24 | 47.20 → 53.44 | 13.2% |

For the longer replay, QKVZ, output, experts and vocabulary GEMV reached
236.8, 218.4, 207.8 and 244.5 GB/s. Decode speed excludes prefill and uses
uninstrumented runs. The other stages still cost about 12.3–12.7 ms/token.
On the counting replay the three families took about 6.09 ms together.
Reading their weights at 284 GB/s alone would take 4.75 ms. Even reaching
that rate for all three would save only about 1.34 ms more per token at the
same precision and traffic volume.

## Implementation and limits

* The [TileLang kernel](quant/gemv.py) issues L2 prefetch hints at 128-byte
  intervals for a future 4 KiB block. The distance is 64 KiB for dense
  projections and 48 KiB for grouped experts. Hints can cross panel
  boundaries. They are clamped to the current weight tensor and expert.
* Each inner iteration loads two non-temporal 256-byte groups before the
  first dependent lookup. Eight two-vector LUTI4 operations expand the
  packed codes using ZT0. Four indexed SDOT instructions consume the
  resulting vectors. There is no temporary expanded weight buffer.
  Apple Clang emitted both LDNT1B groups before LUTI4 in the vocabulary
  kernel. Its standalone assembly contained no vector stack spills.
* Two consecutive 128-element K blocks accumulate separately into ZA
  groups 0 and 2. On this 512-bit schedule a masked zero clears the even
  groups while preserving FP32 group 1. Scale application and FP32 FMA
  retain the old block order. Q8, other block sizes and odd block counts
  keep the reference loop.
* For 2048-by-512 experts, the last gate/up panel starts prefetching down
  weights. The last four down panels overlap with prefetch of the next
  selected expert on that worker. The next ID is validated before use.
  The counting replay reached 205.4 GB/s without this extra prefetch and
  209.0 GB/s with it. Small differences can vary with scheduling and load.
* Two persistent workers still execute 1,229 commands in 426 regions.
  An exploratory eight-worker schedule sped up the head but reduced
  end-to-end throughput to about 37 tokens/s. Extra workers were dropped.
  Prefetching only 4 KiB ahead gave about 50 tokens/s in an early trial.

The remaining gap includes work beyond a continuous read stream. For
example, a 4 KiB block of codes requires 64 LUTI4 instructions and 32 SDOT
instructions, followed by INT32 conversion and scale application. Short
expert streams also change addresses and compute nonlinear activations.
These measurements do not isolate how much time each instruction contributes.

## Reproduce

Follow the [Qwen4 setup](README.md) and run from the TileLang root.
The ordinary Q4 command selects the new pipeline. For an in-process
reference use `QuantProgram(model, pipeline=False)`.

```sh
export PYTHONPATH="$PWD"
python -m pytest -q examples/arm_sme/qwen4/quant
python -m examples.arm_sme.qwen4.quant.bench_pipeline --repeats 5 --out /tmp/q4-pipeline.json
python -m examples.arm_sme.qwen4 --backend sme-mega-q4 --chat --max-new-tokens 128
```
