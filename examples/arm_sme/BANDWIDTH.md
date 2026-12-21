# Sustained streaming bandwidth on M4 Max

On this Mac Studio, a TileLang SME2 read stream sustained **287.2 GB/s with
two tasks** and **297.8 GB/s with eight**. An independent NEON read loop
reached 293.7 GB/s. TileLang Metal sustained 518.1 GB/s with amortized
submission overhead. For a two-thread SME decoder, use roughly **287 GB/s**
as a reference for large, contiguous weight reads.

Apple [rates this 16-core CPU, 40-core GPU configuration at 546 GB/s](https://support.apple.com/en-ie/122211).
The machine has 128 GiB of unified memory and ran macOS 26.7.3 with Apple
Clang 21. GB/s here means useful bytes divided by elapsed nanoseconds.
These tests did not collect memory-controller counters. Cache hits, write
allocation, prefetches, evictions and redundant reads can all make physical
traffic differ from the numerator.

## Native ZAStencil

I built [ZAStencil at d7f6c96](https://github.com/summerspringwei/ZAStencil/tree/d7f6c9614bb961dcfa51a4d066887f3944b281fd)
with its Makefile. All [60 FP32 cases](bandwidth-results/zas-sweep.json)
passed the native reference check. Each kernel runs on one calling thread.
The harness reports Gpoints/s. For a single stencil application, count one
4-byte input and one 4-byte output per point, so useful GB/s = 8 × Gpoints/s.
This ignores halos, padding, coefficients and internal reuse. Counting every
stencil neighbor as a fresh memory read would overstate the data requirement.

| Direct-MLA case | Input + output | Median GB/s | Best GB/s |
| --- | ---: | ---: | ---: |
| Star R1, 2048² | 32 MiB | 217.22 | 225.01 |
| Star R1, 8192² | 512 MiB | 97.72 | 97.86 |
| Box R1, 8192² | 512 MiB | 101.94 | 102.41 |

Each row uses [five independent windows](bandwidth-results/zas-confirm.json)
of 0.7 seconds per method. The fastest original sweep result was 223.57 GB/s
on the 2048² star. Its working set is sensitive to cache reuse between
iterations. The 4096² star fell to 101.50 GB/s. Use the 8192² results for
large grids.

The [star kernel](https://github.com/summerspringwei/ZAStencil/blob/d7f6c9614bb961dcfa51a4d066887f3944b281fd/src/star2d_r1_fp32.c)
uses grouped loads, reuses neighboring values in registers, prefetches
16 grid rows ahead on large grids and issues grouped non-temporal stores.
It also computes shifted neighbors, accumulates in ZA and handles boundaries.
In the sweep the fastest 8192² outer-product case by grid rate was Box R3
at 451.38 GFLOP/s and 36.85 useful GB/s. Each point accounts for 98 FLOPs
but only eight useful bytes. High stencil FLOP/s need not imply high DRAM traffic.

## TileLang streams

The [SME2 kernel](bandwidth.py) divides 768 MiB into contiguous slabs. Each
task gets private ZA state through the existing TileLang parallel launcher.
Task counts describe work submitted to Grand Central Dispatch. Scheduling
and physical core placement are up to macOS. Four groups per iteration
transfer 4 × 4 × 64 bytes = 1 KiB. Read modes accumulate independent partial
checksums via grouped FP32 MLA into ZA. Copy modes write a separate 768 MiB
array. The driver checks every checksum or copied element against PyTorch.
Allocation, initialization, compilation and verification are outside the timer.

| Tasks | SME2 read GB/s | SME2 copy GB/s | NEON read GB/s |
| ---: | ---: | ---: | ---: |
| 1 | 161.46 | 197.05 | 104.41 |
| 2 | 287.24 | 344.99 | 194.28 |
| 4 | 282.44 | 341.16 | 290.22 |
| 8 | 297.78 | 369.53 | 293.72 |
| 12 | 295.20 | 367.89 | 289.14 |
| 16 | 295.74 | 371.68 | 279.98 |
| 24 | 297.31 | 373.65 | 289.00 |
| 32 | 293.11 | 368.27 | 277.96 |
| 48 | 296.88 | 374.38 | 289.37 |

[SME2 samples](bandwidth-results/confirm.json) use non-temporal transfers
and prefetch one iteration ahead, with one second of warm-up and 101 timed
calls per configuration. A [second run](bandwidth-results/repeat.json)
gave 297.54 GB/s for eight-task reads and **375.14 GB/s** for 48-task copies.
The [independent C/NEON control](bandwidth_neon.c) sums 16 vectors per loop
using the same input size, with [51 timed calls](bandwidth-results/neon.json).
All rates use median wall time. **Copy counts input plus output**, so
375.14 GB/s represents 187.57 GB/s of source reads. The read metric only
counts input, excluding checksum writes.

### What changes the result

* **Store policy.** With 16 tasks and ordinary reads, switching from ordinary
  to non-temporal stores increased [copy throughput](bandwidth-results/sweep.json)
  from 242.96 to 366.98 GB/s. This is consistent with avoiding cache allocation
  traffic on a large write-only destination. It gives little reason to expect
  an equivalent gain for a weight stream with small outputs.
* **Load policy and prefetch.** In the [matched sweep](bandwidth-results/prefetch.json),
  two-task non-temporal reads rose from 281.67 to 288.87 GB/s with 1 KiB
  lookahead, then fell to 282.63 GB/s at 64 KiB. At 16 tasks, ordinary and
  non-temporal reads without prefetch reached 287.66 and 295.57 GB/s.
* **Register pressure.** In the [group sweep](bandwidth-results/tune.json),
  two-task non-temporal reads with four and eight groups reached 282.66 and
  139.37 GB/s. Loading eight groups before issuing the MLAs needs 32 vector
  registers for data alone. In the one-row-prefetch builds Clang emitted
  grouped LDNT1W and FMLA without vector stack traffic for four groups.
  The eight- and sixteen-group loops contained vector spills and reloads.
* **Concurrency.** Two SME tasks already reach 96.5% of the best sustained
  SME read rate. Both CPU implementations level off near 290–300 GB/s.
  This points to a shared limit on the CPU read path for these streams.
  The tests cannot isolate the limiting cache interface, interconnect link,
  request concurrency or memory-controller policy.
* **GPU comparison.** The [TileLang Metal kernel](bandwidth_metal.py) assigns
  adjacent columns to adjacent threads. Its [best configuration](bandwidth-results/metalconfirm.json)
  used 64 threads per threadgroup and 48 FP32 inputs per thread, writing
  one checksum per thread. Median throughput was **518.05 GB/s** across
  51 batches of 12 launches, 94.9% of Apple's rating. The 16 MiB checksum
  output per launch is excluded. [Synchronizing after each launch](bandwidth-results/metalsingle.json)
  gave 469.21 GB/s over 101 samples. Both include host wall time and completion.
  This shows the memory system can serve much higher rates through the GPU.
  Dispatch frequency matters when transferring this result to inference.

## Implications for Qwen4

The [previous counting replay](qwen4/QUANT.md) used two persistent SME
threads. Dividing logical weight and scale bytes by each family's time
gives the following comparison with the two-task 287.24 GB/s stream.
The launchers and workloads differ, so these percentages are approximate.

| Family | Effective GB/s | Fraction of read reference |
| --- | ---: | ---: |
| Wide linear projections | 277.80 | 96.7% |
| Wide vocabulary projection | 276.12 | 96.1% |
| Q4 routed experts | 153.58 | 53.5% |
| Q4 linear projections | 162.59 | 56.6% |
| Q4 vocabulary projection | 158.56 | 55.2% |

The wide dense projections leave little room for pure streaming gains.
The Q4 stages also quantize activations, perform LUTI4 expansion, accumulate
SDOT results, convert and scale blocks, and perform family-specific work
such as selected-expert indexing, SwiGLU or argmax. A useful next experiment is
to time the same packed panels with a checksum, then add lookup, dot products
and scaling one step at a time. These bandwidth measurements alone cannot
attribute the Q4 gap to any one instruction. The decoder was unchanged.

## Reproduction

From the TileLang root after the [SME build](README.md), run these tests
sequentially on an otherwise idle machine. The Metal path requires an MPS
build with `torch.mps.compile_shader`. The measurements used PyTorch 2.16.0.
For each timing row, divide `bytes` by the median of `samples_ns` to recover
GB/s. Both fields describe a whole batch for Metal.

```sh
export PYTHONPATH="$PWD"
d=examples/arm_sme
python "$d/bandwidth.py" --modes read copy ntcopy --warmup .65 --out /tmp/sweep.json
python "$d/bandwidth.py" --modes read ntread ntcopy ntboth --groups 1 2 4 8 16 \
  --workers 2 16 --warmup .3 --repeats 31 --out /tmp/tune.json
python "$d/bandwidth.py" --modes read ntread ntboth --ahead 0 1 4 16 64 \
  --workers 2 16 --warmup .35 --repeats 41 --out /tmp/prefetch.json
python "$d/bandwidth.py" --modes ntread ntboth --ahead 1 --warmup 1 --repeats 101 \
  --workers 1 2 4 8 12 16 24 32 48 --out /tmp/confirm.json
python "$d/bandwidth.py" --modes ntread ntboth --ahead 1 --warmup 1 --repeats 101 \
  --workers 2 8 16 48 --out /tmp/repeat.json
clang -O3 "$d/bandwidth_neon.c" -o /tmp/bwneon
/tmp/bwneon > /tmp/neon.csv
python "$d/bandwidth_metal.py" --threads 128 256 --out /tmp/metalgrid.json
python "$d/bandwidth_metal.py" --threads 64 128 256 512 --depth 48 64 96 \
  --lanes 1 --warmup 1 --repeats 51 --out /tmp/metalconfirm.json
python "$d/bandwidth_metal.py" --threads 64 --depth 48 --lanes 1 \
  --batch 1 --warmup 1 --repeats 101 --out /tmp/metalsingle.json
```

To reproduce the native sweep with ZAStencil checked out next to TileLang, run

```sh
b=$(mktemp -d)
make -C ../ZAStencil -j4 BUILD_DIR="$b"
for k in "$b"/*_fp32; do
  ZAS_WINDOW=0.35 "$k"
done
for r in 1 2 3 4 5; do
  ZAS_SIZES=2048,8192 ZAS_WINDOW=0.7 "$b/star2d_r1_fp32"
  ZAS_SIZES=8192 ZAS_WINDOW=0.7 "$b/box2d_r1_fp32"
done
```
