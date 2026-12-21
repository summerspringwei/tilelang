# Qwen4-35B-A3B-FP8 on TileLang SME2

A CPU text inference example for one to eight unpadded requests on an Apple M4 Max with a 512-bit streaming vector length. It uses the original [Qwen FP8 release](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), including its tokenizer compatibility directory. It does not need an expanded checkpoint or any CUDA libraries.

For the [batch 1–8 decode schedule and operator measurements](BATCH.md),
use `Engine(backend="sme-mega-wide").batch(size)` at checkpoint precision or
`Engine(backend="sme-mega-q4").batch(size)` for Q4. Requests in a batch must
have equal tokenized lengths. Compile the plan once and reuse it.

The CLI and `Engine()` default to **`sme-mopa`** with parallel batch-one decode. See the [decode measurements and bandwidth analysis](DECODE.md), [current operator profile](decode-results/operators.html) and [MOPA prefill design](MOPA.md). Pass `--baseline-decode` or `Engine(fast_decode=False)` to rerun the original MOPA schedule.

For faster approximate decode use **`--backend sme-mega-q4`**. It adds about 16.69 GiB of packed weights and changes numerical precision for three operator families. Generated tokens may change. See the [Q4 performance and accuracy report](QUANT.md).

For low dispatch overhead use **`--backend sme-mega`**. For the fastest measured decode at the original precision use **`--backend sme-mega-wide`**. Both fuse the cached step into one streaming kernel shared by two threads. The [megakernel report](MEGA.md) explains the schedule tradeoff and the limits on eligible requests.

To run the unfused native replay baseline use **`--backend sme-native`**. The [native replay report](NATIVE.md) covers preallocation, dispatch costs, expert kernel schedules and measurements on the M4 Max. It uses the [TileLang text decoder](fused/model.py) for prefill and replays the cached step in C++ when the request fits the indexer budget.

For eager execution with the same TileLang arithmetic, use **`--backend sme-fused`**. The [fused executor report](FUSED.md) covers operator fusion, numerical comparisons, dispatch tracing and dense weight compression.

## Run

Use the [SME build instructions](../README.md) and the local TileLang checkout. Run these commands in the **TileLang repository root** on macOS. The tested environment uses Python 3.13, PyTorch 2.16.0, Apple Clang 21, Transformers 5.27.1 and safetensors 0.8.0.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD"
uv pip install -r examples/arm_sme/qwen4/requirements.txt
python -m examples.arm_sme.qwen4 --prompt "What is the capital of France? Answer in one word."
python -m examples.arm_sme.qwen4 --backend sme-mega --chat --max-new-tokens 128
```

The default model path is `~/Models/Qwen4-35B-A3B-FP8`. Use `--model /path/to/weights` to override it. For a fresh machine only, download the pinned checkpoint with the command below. It requires about 60.2 GB of disk space.

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
    --local-dir "$HOME/Models/Qwen4-35B-A3B-FP8"
```

The loader uses local files and the Transformers implementation of Qwen4. It does not execute Python modules shipped in the checkpoint. Use `/reset` and `/exit` in chat mode. Each turn re-encodes the conversation and uses a new cache. Within a turn the generated tokens reuse the attention and recurrent cache. Generation is greedy with reasoning off by default. The example does not implement vision, speculative MTP, sampling, batched serving or training. The checkpoint's long-context limit has not been stress tested. Prefill buffers grow with prompt length.

## Choosing a backend

| Option | Routed expert weights | Execution |
| --- | --- | --- |
| `--backend sme-mega` | Packed FP8 and original scales | One persistent two-lane megakernel for each eligible cached step |
| `--backend sme-mega-q4` | FP8 prefill plus 4-bit cached-step panels | Wide schedule with 4-bit weights and 8-bit activations for routed experts, large linear attention projections and the LM head |
| `--backend sme-mega-wide` | Packed FP8 and original scales | Same megakernel with more parallel BF16 projections |
| `--backend sme-mega-expanded` | BF16 at load | Megakernel with the existing BF16 expert projections |
| `--backend sme-native` | Packed FP8 and original scales | Persistent decode buffers, grouped expert MLP, vector top-k and one native host call per step |
| `--backend sme-native-expanded` | BF16 at load | Same native host loop with the existing BF16 expert projections |
| `--backend sme-fused` | Packed FP8 and original scales | TileLang text operators, including attention, routing, activations and greedy selection |
| `--backend sme-fused-expanded` | Convert FP8 to BF16 panels at load | Same fused execution with BF16 routed expert kernels |
| `--backend sme-mopa` | Packed E4M3FN with original block scales | FP16 MOPA for grouped prompts, FP16 DOT and FP32 MLA for decode, BF16 dense panels |
| `--backend sme-mopa-expanded` | Convert FP8 to BF16 panels at load | BF16 MOPA for grouped prompts, BF16 DOT for decode |
| `--backend sme` | E4M3FN, original 128 × 128 multipliers | Decode in registers, SME2 FP16 dot with FP32 block accumulation |
| `--backend sme-expanded` | Convert the same FP8 checkpoint to paired BF16 at load | SME2 BF16 dot with FP32 accumulation |
| `--backend torch` | Expand to BF16 at load | Transformers eager experts with a vectorized CPU convolution and PyTorch recurrent rule |
| `--backend transformers` | Expand to BF16 at load | Original Transformers model computation with the same sharded embedding loader |

The compact path stores 32.21 GB of expert codes and their scales. Expanding the experts adds about 32.21 GB of live weight data. All modes use file-backed FP8 n-gram lookups and the original BF16 dense weights. Peak memory also includes file mappings, packing temporaries, application and cache state. Run one model per process. The original `sme` and `sme-expanded` modes keep large dense matrices in PyTorch. The MOPA modes also pack eligible large projections for prefill. For MOPA comparisons, use `--no-dense` to disable the dense replacements and projection fusions. Fused and native executors require dense panels and the optimized decode schedule.

## Implementation

- [checkpoint.py](checkpoint.py) constructs a Transformers causal model on the meta device and assigns validated tensors. It loads only text components. The 128 n-gram shards stay memory mapped. Only the rows selected by Qwen's hash function are converted and scaled. Text generation uses the supplied Jinja template and token vocabulary.
- [decode.py](decode.py) stages FP8 loads, prefetches future panels, combines scaled blocks in ZA, and updates the four-tap recurrent convolution cache. During short unpadded requests, grouped attention uses all cached keys within the indexer budget. [bench_decode.py](bench_decode.py) compares implementations including the alternative widening MLA layout.
- [mopa.py](mopa.py) implements the packed projections, expert kernels and ZA transpose. [optimized.py](optimized.py) selects kernels by shape, merges compatible projections and groups routes. See [MOPA.md](MOPA.md) for scheduling and precision details.
- For the original SME modes, [layers.py](layers.py) packs gate and up matrices along the output dimension. A decode step sends eight selected experts to one TileLang launch per projection. During prefill, flattened routes are sorted into groups of four, two or one matching tokens to amortize conversion. An inverse scatter preserves the router slot order. PyTorch handles SiLU, gating and output reduction.
- [kernels.py](kernels.py) uses grouped SME2 loads, indexed dot products and ZA register groups. Each finite E4M3FN code maps exactly to a binary16 value divided by 256 through sign extension, a shift and a mask. The kernel compensates with 256 times the per-block scale. Activation vectors pass through FP16. This is software expansion of FP8 weights on hardware supporting FP16 arithmetic. The engine does not reproduce dynamic FP8 activation quantization. Floating-point order and rounding can change logits and generated tokens.
- [delta.py](delta.py) uses a causal depthwise convolution and a two-pass FP32 gated delta rule. The first pass computes the projection of the previous state onto the key. The second fuses the rank-one update and query projection for each group of 64 output lanes. The updated states reside in the Transformers cache.
- [engine.py](engine.py) provides the Python entry point. An engine instance keeps weights packed for repeated calls.

```python
import torch
from examples.arm_sme.qwen4.engine import Engine

torch.set_num_threads(4)
engine = Engine(backend="sme-mopa")
result = engine.generate("Explain sparse expert routing in one sentence.", max_new_tokens=64)
print(result.text, result.decode_rate)
```

## Validation and benchmarking

```sh
python -m pytest -q examples/arm_sme/qwen4
python -m examples.arm_sme.qwen4.benchmark --backends torch sme sme-expanded \
    --threads 4 --tokens 16 --repeats 3 --out /tmp/qwen4-results.json
```

The tests use small local tensors and a synthetic Qwen4 checkpoint. The benchmark uses the complete downloaded text model. It launches each backend in a separate process. The first backend generates a greedy continuation. Each remaining backend sees the same prompt and continuation for its logit comparison. Timed rounds replay the same inputs after a warmup. Prefill includes the first prediction. The next 15 single-token model calls constitute decode. Reported rates include model dispatch and argmax. They exclude checkpoint loading, tokenizer work, text printing, score collection and JIT warmup. Timing dispersion and peak resident memory are recorded in JSON.

### Mac Studio results

[Current decode results](DECODE.md) compare the original and updated MOPA schedules. The [initial MOPA comparison](MOPA.md) also includes the earlier DOT baselines.

#### Original DOT baseline

Measured with the above benchmark and the pinned FP8 checkpoint on an M4 Max with 128 GB of unified memory. The CPU ran the text model with four PyTorch threads. The TileLang SME2 kernels use the serial CPU grid. The GPU was unused. [Raw measurements](m4-max.json) include each timing sample and the prompt.

| Backend | Load (s) | 35-token prefill (s) | Decode (tokens/s) | Speedup over torch | Peak RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| torch | 26.24 | 2.555 | 6.58 | 1.00× | 77.25 |
| sme | 24.32 | 1.579 | 9.72 | 1.48× | 61.37 |
| sme-expanded | 32.89 | 1.487 | 11.85 | 1.80× | 92.77 |

In this baseline, compact mode reduces peak process memory by 31.4 GiB compared to expanded SME. For short prompts on this 128 GB machine, `--backend sme-expanded` gave the fastest decode. It expands the FP8 experts in RAM from the same files. Loading and initial compilation can dominate a single short request. Use `--chat` to keep weights resident.

Both SME variants matched the reference's top prediction at all 16 positions in a counting task. Mean and minimum cosine similarity between the full logit vectors were 0.9830 and 0.9127 for compact SME and 0.9848 and 0.9349 for expanded SME. The reference uses BF16 expert weights and the optimized CPU convolution described above. This is a short replay test with one prompt. It does not establish equivalent quality across prompts or predict long-context throughput. For an independent generation check, the original SME backend returned “Paris” when asked for the capital of France.

### Per-operator results

[Compare the optimized fused operators](decode-results/README.md) or [compare the original 49 named operators](m4-max-operators/README.md) across prefill and cached decode for both SME2 backends. The [interactive profile](m4-max-operators/operators.html) includes group sizes, ATen operations and arithmetic and bandwidth limits. See [methodology and reproduction commands](PROFILING.md).
