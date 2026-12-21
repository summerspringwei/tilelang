# Qwen4 on M4 Max, batch 1 through 8

For **one interactive request**, the optimized Q4 plan decoded **61.01 tokens/s**.
For **eight concurrent requests**, it produced **144.25 tokens/s total** on the
short sweep. At the original checkpoint precision the corresponding rates were
**32.81** and **92.42**. The per-request delay rose with batch size. For example,
at batch 8 each Q4 request got about 18 tokens/s.

The [per-operator CSV](batch-results/operators.csv) gives the time, profile share,
weight traffic and logical GB/s for every batch size. Blank bandwidth cells mark
operators without a packed projection or routed panel stream.

## Run

Follow the [setup](README.md). Create the fixed-size plan once and reuse it.
Both examples use the same Qwen4-35B-A3B-FP8 files. Choose `sme-mega-wide`
to preserve the E4M3 experts and BF16 dense weights, or `sme-mega-q4` for
[approximate Q4 decode](QUANT.md). The Q4 version still uses BF16 for several
dense layers. It quantizes the linear-attention QKVZ and output projections,
routed experts and vocabulary projection.

```python
import torch
from examples.arm_sme.qwen4.engine import Engine

torch.set_num_threads(4)
engine = Engine(backend="sme-mega-wide")
decoder = engine.batch(2)
result = decoder.generate(["Write a short essay about history.",
                           "Write a short essay about music."], max_new_tokens=64)
print(result.text)
```

Use `engine.batch(1)` for the tuned single-row schedule. Existing `Engine.run`
and CLI behavior remain available for comparison. Each batch needs 1–8
unpadded prompts of the same tokenized length. The `run` method also accepts
a CPU int64 token matrix and a positive output count. The prompt length plus
output count minus one must fit the 2,048-token full-history budget. The API
rejects other lengths before entering native code. Prefill runs independently
per prompt. KV, lexical, convolution and recurrent histories stay private.
Completed rows discard further tokens until the last row finishes. A plan
serves one batch at a time. This is static batching without request replacement.

## Cached decode measurements

Each row is the median of three uninstrumented runs on the M4 Max, with
two persistent workers and PyTorch configured for four threads. The batch
uses the first B of eight different 30-token prompts about different subjects,
with the same chat template. Eight fixed greedy steps follow prefill. No
teacher tokens, EOS truncation, tokenization, compilation, cache reset, text
decoding or prefill enter the timed section. The comparison is the sum of the
median serial times for those same requests on the original single-row plan
at the same precision. Timings can vary with other work on the machine.

| B | FP8 ms/step | FP8 tok/s | vs serial | FP8 GB/s | Q4 ms/step | Q4 tok/s | vs serial | Q4 GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30.48 | 32.81 | 1.13× | 214.3 | 16.39 | 61.01 | 1.13× | 239.5 |
| 2 | 41.27 | 48.47 | 1.66× | 173.3 | 22.00 | 90.90 | 1.70× | 195.4 |
| 3 | 50.63 | 59.25 | 2.03× | 155.6 | 28.90 | 103.80 | 1.93× | 174.5 |
| 4 | 60.08 | 66.58 | 2.28× | 142.1 | 34.15 | 117.14 | 2.18× | 156.0 |
| 5 | 68.95 | 72.51 | 2.49× | 140.1 | 40.88 | 122.32 | 2.28× | 152.4 |
| 6 | 75.00 | 80.00 | 2.74× | 135.7 | 45.49 | 131.89 | 2.45× | 143.4 |
| 7 | 82.23 | 85.13 | 2.93× | 132.6 | 51.66 | 135.50 | 2.53× | 136.3 |
| 8 | 86.56 | 92.42 | 3.18× | 132.8 | 55.46 | 144.25 | 2.69× | 136.4 |

The [FP8](batch-results/fp8.json) and [Q4](batch-results/q4.json) records
include inputs, predictions, serial samples, uninstrumented batch samples,
expert multiplicities and per-stage medians. Verification checks every
BF16 logit bit and selected token against the corresponding serial backend
at each cached position. This covers 288 vectors per format for the sweep.
It does not establish equivalence between Q4 and FP8.

### Sensitivity to prompt mix and length

A second B8 run used eight different tasks, including translation, programming
and creative writing. Each prompt had 30 tokens followed by 32 cached steps.
Both precision paths matched all 256 serial logit vectors in this check.
The longer run changed both route overlap and attention length. Its rates
should be more useful for capacity planning than the eight-step sweep.

| Format | ms/step | Total tok/s | Per request tok/s | vs serial | Expert jobs/step | Expert ms/step |
|---|---:|---:|---:|---:|---:|---:|
| [Checkpoint](batch-results/fp8-diverse.json) | 108.05 | 74.04 | 9.25 | 2.52× | 1,925.5 | 57.99 |
| [Q4](batch-results/q4-diverse.json) | 61.11 | 130.91 | 16.36 | 2.46× | 1,887.9 | 18.39 |

## What the bandwidth numbers mean

The [284 GB/s reference](../BANDWIDTH.md) is a sustained CPU read target.
No DRAM counters were used. Separate profiled runs divide the scheduled packed
weight and scale bytes by the elapsed time of those stages. The combined
column uses the median sum of stage times per run. The CSV normalizes
each stage's median time by the sum of all stage medians. A dense matrix
counts once per step. Each group of up to four same-expert routes counts
one read of the expert. Prefetch hints, activations, state traffic, cache hits
and refetches are excluded from the numerator. The expert timer includes
input conversion, route grouping where needed, SwiGLU and both projections.

| Projection, logical GB/s | FP8 B1 | FP8 B8 | Q4 B1 | Q4 B8 |
|---|---:|---:|---:|---:|
| Linear QKVZ | 271.7 | 181.7 | 231.5 | 90.2 |
| Linear output | 271.5 | 166.4 | 217.5 | 78.2 |
| Linear decay and beta | 115.9 | 55.8 | 122.0 | 57.6 |
| GQA query and gate | 272.3 | 178.5 | 270.9 | 172.7 |
| Routed experts | 112.8 | 103.6 | 204.3 | 152.1 |
| Vocabulary | 270.3 | 188.8 | 239.4 | 94.3 |

The largest BF16 projections at B1 reached about 95–96% of the reference.
The experts and several small matrices remain well below it. Batching
reduced scheduled projection bytes per token from 5.61 to 1.05 GB for FP8
and from 2.91 to 0.55 GB for Q4. At B8 the 2,560 selected slots per step
required an average of 1,216.5 FP8 or 1,221.1 Q4 expert jobs. The different
greedy continuations produce different routes. Reusing a weight eight times
increases arithmetic per byte. For instance a BF16 projection at B8 would
need 2.27 TFLOP/s of useful arithmetic to consume 284 GB/s. At Q4 with
one FP32 scale per 128 weights it would require 8.55 TOP/s before lookup,
conversion and scaling.

## Changes to the schedule

* [Lowering](mega/lower.py) emits one native call per batch step. Shared
  projections execute once. Independent stages can split rows between
  workers. [Capture](batch/program.py) binds producer and consumer views to
  shared contiguous activation matrices, including subviews, KV appends
  and sharded lexical lookup. Shared stages have separate stack frames to
  bound per-thread scratch.
* [BF16 projections](batch/panels.py) reuse the packed K pairs across
  indexed DOTs at B2–3. B4–8 transpose pairs through ZA and use four
  BFMOPA tiles. Q4 expands each code group once and issues indexed signed
  DOTs across rows. Alternating ZA groups retain INT32 partial sums and
  ordered FP32 scaled totals for up to eight rows.
* [Routed experts](batch/experts.py) bucket the selected slots by expert
  ID. Each worker takes whole jobs in descending group size, writing to
  original route slots. E4M3 codes widen directly to half precision and
  use FP16 DOT with FP32 accumulation. FP8 reads four groups ahead of
  conversion and prefetches 64 KiB ahead within the current expert.
  These kernels introduce no additional quantization.
* Full attention and the gated delta update split by head at every batch
  size. The first pass over recurrent state prefetches the next head.
  During development this reduced the B8 delta stage from about 11.7 to
  9.0 ms. A Q4 integer outer-product experiment increased B8 QKVZ time
  from about 4.4 to 8.2 ms, so the Q4 path retains indexed DOT.

## How much can better locality fix?

The [expert probe](batch/locality.py) replays 40 B1 grouped commands.
The rotating case reads the actual eight selected experts in each layer.
The small working set substitutes the first layer's expert zero for every
slot while preserving the number of DOTs, scales and nonlinearities.
This is a synthetic locality diagnostic only. It changes predictions.
The [31 alternating samples](batch-results/locality.json) follow 12 warmups.

| Logical panel GB/s | Rotating | Repeated expert | Change |
|---|---:|---:|---:|
| FP8 | 113.1 | 119.3 | +5.5% |
| Q4 | 212.0 | 225.1 | +6.2% |

Shrinking the FP8 working set from about 1 GB to 3.15 MB helped little.
This points to substantial work inside the kernel. Every 128 code bytes
require four widening shifts and four masks to reconstruct half values,
followed by FP16 DOT, block scaling and the MLP epilogue. Even the repeated
case reaches only 42% of the streaming reference. The probe cannot apportion
cycles between expansion, DOT and the other work or guarantee cache residency.
The main remaining opportunity for mixed B8 requests is the FP8 expert path,
which accounted for about 54% of the step. The experiment provides no evidence
that prefetch distance alone can bring it to 284 GB/s.

## Reproduction

Run from the repository root with the SME environment active. Loading and
compilation are outside the timed region. The recorded runs reused a loaded
model across formats, with each format retaining its original packed weights.
The commands below also work in separate processes.

```sh
export PYTHONPATH="$PWD"
python -m pytest -q examples/arm_sme/qwen4/{batch,quant,native}
P=examples.arm_sme.qwen4.batch
for spec in fp8:sme-mega-wide q4:sme-mega-q4; do
  label=${spec%:*}
  backend=${spec#*:}
  python -m "$P.benchmark" --backend "$backend" --out "/tmp/$label.json"
  python -m "$P.benchmark" --backend "$backend" --diverse --steps 32 --out "/tmp/$label-diverse.json"
  python -m "$P.locality" --backend "$backend"
done
python -m "$P.report" /tmp
```
