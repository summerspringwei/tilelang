# Qwen4 text inference with TileLang SME2

Use `sme-fused` to run the arithmetic from token lookup through greedy token selection in TileLang. It keeps the routed experts in the checkpoint's FP8 representation. `sme-fused-expanded` converts those weights to BF16 at load time. Both paths run on the CPU and share the same text executor.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD"
python -m examples.arm_sme.qwen4 --backend sme-fused --chat
```

Follow the [setup guide](README.md) for the build, dependencies and checkpoint. The example targets Qwen4-35B-A3B-FP8, a 512-bit streaming vector length, one unpadded text request and greedy generation. Each request starts with a fresh cache. The executor returns logits for the final position. It excludes vision, MTP, training, batched serving and sampling.

## Execution and fusion

[The executor](fused/model.py) uses the existing [panel kernels](mopa.py), [expert GEMV](decode.py) and [recurrent update](kernels.py). The fused path takes over the decoder loop and launches TileLang kernels for the model arithmetic that `sme-mopa` delegates to Transformers and PyTorch.

| Stage | What runs together |
| --- | --- |
| [Embedding and PLE](fused/embedding.py) | Token lookup replicates the four residual streams. N-gram hashing updates the two-token history. Sharded lookup applies the scale through a precomputed table. The lexical gate combines the key-query reduction, signed square root, sigmoid and value weighting. A final kernel adds convolution and residual terms. |
| [Hyper-connections](fused/pointwise.py) | Group RMS normalization uses ZA sums of squares. The input mixer combines sigmoid, weighting and stream reduction. The residual update combines sigmoid, scaling and addition. Small projections use a direct reduction. |
| [Linear attention](fused/linear.py) | QKV and Z share a projection, as do A and B. A four-tap ring-buffer kernel performs convolution, SiLU and history update. One launch prepares normalized Q/K, V, decay and beta. The recurrent kernel updates state and projects the query. RMS normalization and the configured output gate share a kernel. This checkpoint uses sigmoid for that gate. |
| [Grouped-query attention](fused/attention.py) | TileLang computes RoPE, group pooling and causal group selection. One attention launch computes QK, stable row softmax, the weighted value sum in ZA and output gating. Each worker reuses one row of scratch space. No full attention matrix or repeated KV heads are needed. |
| [Sparse and shared MLP](fused/moe.py) | One kernel selects the top eight, normalizes their scores and schedules the routes. A single projection produces gate and up. SwiGLU reads the merged output directly, skips padded routes and converts to the down projection's input type. The final reduction includes route weighting, the shared gate and addition. |
| [Vocabulary and selection](fused/model.py) | The final mixer and BF16 output projection operate on the last row. A TileLang argmax selects the next token. |

Python still coordinates these kernels and dispatches the requested embedding shards. Transformers supplies the tokenizer, configuration and module layout. PyTorch loads and packs weights, owns tensor storage and performs operations such as reshaping, slicing, copying, cache concatenation and reading scalar indices. Setup also computes constants such as lookup tables. The implementation is a sequence of kernels with explicit fusion boundaries.

## Dense weight compression

Here **dense** means the matrices used for every token, including the attention projections, hyper-connection projections, shared MLP and vocabulary head. The compact model already stores its routed experts in FP8. Those experts are selected separately for every token. The dense matrices are still BF16 in both fused modes.

**Compression** would store those BF16 matrices at fewer bits per weight. For example, an INT8 weight-only kernel could load 8-bit codes, accumulate a block with the activation vector, and apply the block's scale inside the kernel. It should avoid materializing a full BF16 matrix on each decode step. Packing a BF16 matrix into 64-column panels changes the layout and preserves the bit width.

| Matrix weights read for one token | Current BF16 | Hypothetical 8-bit codes |
| --- | ---: | ---: |
| Vocabulary head alone, 248,320 × 2,048 | 1.017 GB | 0.509 GB |
| All dense projections including that head | 4.630 GB | 2.315 GB |

These decimal sizes use the [full projection count](DECODE.md) and exclude new scales and alignment. With about 1.007 GB of active FP8 expert weights and scales, the total projection payload would fall from roughly 5.64 GB to 3.32 GB per token before new metadata. These are logical reads. Actual memory traffic also depends on caches and intermediate tensors. The speedup depends on conversion cost and how much time the rest of the model takes. Quantization can change routing and output tokens. The measurements below use the original BF16 dense weights.

## Validation

```sh
python -m pytest -q examples/arm_sme/qwen4/fused
mkdir -p /tmp/qwen4-fused
python -m examples.arm_sme.qwen4.benchmark \
    --backends sme-mopa sme-fused sme-mopa-expanded sme-fused-expanded \
    --threads 4 --tokens 16 --repeats 3 \
    --out /tmp/qwen4-fused/benchmark.json --profiles /tmp/qwen4-fused
```

[The tests](fused/test_fused.py) compare attention, routing, recurrence gating, sparse SwiGLU and other stages against PyTorch. A synthetic checkpoint exercises prefill and three cached steps in both formats. The expanded test crosses an eight-token indexer budget. A dispatch check restricts the PyTorch operations during replay to storage, tensor layout and scalar access. The real model's 2,048-token indexer budget and maximum context have not been stress tested. The current cache concatenates keys and values as the sequence grows and recomputes pooled index keys once selection is necessary.

For the [full-checkpoint benchmark](fused-results/benchmark.json), each backend runs in its own process on an M4 Max with 128 GB of unified memory. The first backend generates the continuation. Every comparison replays the same tokens and starts from an empty cache. Rates use the median of three warmed runs. Prefill includes the first prediction from the 35-token prompt. Decode covers 15 cached steps. Loading, JIT compilation, tokenization and printing are excluded.

| Backend | Prefill tokens/s | Decode tokens/s | Decode ms/token | Mean / min logit cosine | Top-1 matches | Peak RSS GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sme-mopa` | 73.44 | 16.64 | 60.10 | 1.0000 / 1.0000 | 16/16 | 61.41 |
| `sme-fused` | 62.85 | 16.03 | 62.37 | 0.9849 / 0.9401 | 16/16 | 61.40 |
| `sme-mopa-expanded` | 82.80 | 17.26 | 57.93 | 0.9839 / 0.9227 | 16/16 | 92.65 |
| `sme-fused-expanded` | 72.16 | 16.67 | 60.00 | 0.9850 / 0.9264 | 16/16 | 92.78 |

Logit cosines and top-1 agreement use the compact `sme-mopa` reference at every position. Ties in routed logits favor lower expert IDs in the fused path. Reduction order, BF16 rounding and the vector exponential approximation can also change scores. A single counting prompt is a regression check and cannot establish broader generation quality.

## Where the time goes

The [compact](fused-results/sme-fused.json) and [expanded](fused-results/sme-fused-expanded.json) profiles report disjoint stage timings. Values below are medians summed across layers for an entire prompt or divided by 15 for a single decode step. These separate instrumented replays include the nested projections in each stage. Their medians need not sum to the uninstrumented wall time. Each file also lists PyTorch operations recorded on a fresh prefill and one cached step under `aten_prefill_and_one_decode`.

| Stage | Compact prompt ms | Compact ms/token | Expanded prompt ms | Expanded ms/token |
| --- | ---: | ---: | ---: | ---: |
| Routed and shared MLP | 320.689 | 22.994 | 274.381 | 20.884 |
| Linear attention | 114.110 | 16.630 | 116.159 | 16.603 |
| Stream mixing | 69.251 | 11.553 | 66.237 | 11.467 |
| Grouped-query attention | 19.472 | 5.548 | 19.271 | 5.532 |
| Vocabulary projection | 3.695 | 3.692 | 3.657 | 3.679 |
| Residual injection | 6.367 | 1.031 | 6.308 | 1.054 |
| Lexical embeddings | 3.130 | 0.513 | 3.256 | 0.515 |
| Greedy selection | 0.087 | 0.085 | 0.086 | 0.085 |
| Rotary angles | 0.087 | 0.012 | 0.090 | 0.013 |
| Token embedding | 0.016 | 0.009 | 0.017 | 0.009 |

The compact fused path delivered 3.6% fewer decode tokens/s and 14.4% fewer prompt tokens/s than `sme-mopa`. With expanded experts the differences were 3.5% and 12.8%. The CLI keeps `sme-mopa` as its default. The [compact](fused-results/sme-mopa.json) and [expanded](fused-results/sme-mopa-expanded.json) MOPA profiles time individual operations, so their rows have different boundaries from the table.

The MLP, linear attention and stream mixing account for about 51 ms of the compact fused path's 62 ms/token. The merged activation skips padded rows, but both expert matrix multiplications still run on complete 16-row panels during grouped prefill. Reducing that padding would target prompt time. During single-token decoding there is no such padding. Fusion of pointwise operations still leaves the large weight reads, recurrent state traffic and kernel launch costs.
