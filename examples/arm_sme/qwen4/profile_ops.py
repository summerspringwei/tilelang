"""Measure eager CPU operators in real Qwen4 prefill and cached decode calls.

Use one process per backend. Temporary wrappers are scoped to a single-threaded
driver. Token replay and compilation warmup are outside operator timings.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import re
import statistics
from time import perf_counter_ns
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from . import delta, kernels
from .checkpoint import DEFAULT_MODEL, ShardedEmbedding
from .engine import Engine
from .layers import DenseDecode, Projection
from .optimized import PanelExperts, PanelLinear

PROMPT = "Count from one to twenty in digits, separated by commas."


def label(name):
    return re.sub(r"^model\.(?:layers\.\d+\.)?", "", name).replace("linear_attn.layer.", "linear_attn.").removesuffix(".linear")


def delta_flops(heads, dim):
    # Key dot, state decay, outer product, query dot, then residual and beta.
    return heads * (7 * dim * dim + 3 * dim)


class Trace:
    def __init__(self):
        self.phase = None
        self.data = defaultdict(lambda: [0, 0, 0, 0])

    def begin_step(self, module, args, kwargs):
        self.tokens = kwargs["input_ids"].numel()
        self.phase = "prefill" if kwargs.get("cache") is None else "decode"

    def add(self, key, ns, flops, traffic):
        counts = self.data[(self.phase, *key)]
        counts[0] += 1
        counts[1] += ns
        counts[2] += flops
        counts[3] += traffic

    def call(self, key, fn, args, kwargs, traffic):
        start = perf_counter_ns()
        result = fn(*args, **kwargs)
        elapsed = perf_counter_ns() - start
        self.add(key[:-1], elapsed, key[-1], traffic)
        return result


def projection_timer(trace, name, n, k, kernel, group=0):
    def timed(*args):
        rows = args[-1].numel() // n
        work = 2 * rows * k * n
        key = (name, "SME2", f"{k}x{n}")
        start = perf_counter_ns()
        result = kernel(*args)
        elapsed = perf_counter_ns() - start
        # Read one weight panel for each route group. FP8 also loads FP32 scales.
        panels = rows // (group or 1)
        traffic = args[0].nbytes + args[-2].nbytes + args[-1].nbytes
        traffic += panels * (k * n + k * n // 4096 if len(args) == 5 else 2 * k * n)
        trace.add(key, elapsed, work, traffic)
        if group:
            trace.add((name + f".rows{group}", "subgroup", key[-1]), elapsed, work, traffic)
        return result

    return timed


@contextmanager
def instrument(model, trace):
    """Intercept launch sites, including grouped prefill calls that bypass nn.Module."""
    weights = {}
    c = model.config
    factory = kernels.projection
    linear = F.linear
    matmul = torch.matmul
    conv = delta.causal_silu

    def timed_linear(x, weight, *args, **kwargs):
        n, k = weight.shape
        name = weights[id(weight)]
        key = (name, "torch", f"{k}x{n}", 2 * x.numel() * n)
        return trace.call(key, linear, (x, weight, *args), kwargs, x.nbytes + weight.nbytes + x.nbytes // k * n)

    def timed_attention(a, b):
        if a.dtype == torch.float32:
            name = "self_attn.indexer.scores"
        elif a.shape[-1] == c.head_dim and b.stride(-2) == 1:
            name = "self_attn.QK"
        else:
            name = "self_attn.AV"
        batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2]).numel()
        work = 2 * batch * a.shape[-2] * a.shape[-1] * b.shape[-1]
        return trace.call(
            (name, "torch", str(a.dtype), work),
            matmul,
            (a, b),
            {},
            a.nbytes + b.nbytes + batch * a.shape[-2] * b.shape[-1] * a.element_size(),
        )

    def timed_conv(history, weight, length, dilation=1):
        name = "linear_attn.conv_silu" if dilation == 1 else "ple.conv_silu"
        work = 2 * history.shape[0] * length * weight.numel()
        return trace.call(
            (name, "torch", f"width {weight.shape[-1]}", work),
            conv,
            (history, weight, length, dilation),
            {},
            weight.nbytes + history.shape[0] * weight.shape[0] * (2 * length + (weight.shape[-1] - 1) * dilation) * history.element_size(),
        )

    cached_conv = delta.cached_conv

    def timed_cached_conv(kernel, history, mixed, weight):
        return trace.call(
            ("linear_attn.conv_silu", "SME2", "width 4", 2 * weight.numel()),
            cached_conv,
            (kernel, history, mixed, weight),
            {},
            2 * history.nbytes + weight.nbytes + 2 * mixed.nbytes,
        )

    def grouped(experts, n, k, routes, shared, compressed, rows):
        kernel = factory(experts, n, k, routes, shared, compressed, rows)
        name = "mlp.experts.gate_up" if k == c.hidden_size else "mlp.experts.down"
        return projection_timer(trace, name, n, k, kernel, rows)

    def recurrence(layer):
        kernel = layer.kernel
        key = ("linear_attn.gated_delta", "SME2", f"{layer.heads}x{layer.dim}x{layer.dim}", delta_flops(layer.heads, layer.dim))

        def timed(*args):
            return trace.call(key, kernel, args, {}, sum(a.nbytes for a in args) + args[-2].nbytes)

        return timed

    def sequence_timer(layer):
        def timed(*args):
            tokens = args[-2].shape[0]
            key = (
                "linear_attn.gated_delta",
                "SME2",
                f"{layer.heads}x{layer.dim}x{layer.dim}",
                tokens * delta_flops(layer.heads, layer.dim),
            )
            return trace.call(key, original, args, {}, sum(a.nbytes for a in args[:-1]) + args[-3].nbytes)

        original = layer.sequence
        return timed

    def mopa_timer(layer, name, attr):
        original = getattr(layer, attr)
        routed = isinstance(layer, PanelExperts)

        def timed(*args):
            x, y = args[0], args[-2]
            useful = trace.tokens * c.num_experts_per_tok if routed else (1 if attr == "single" else trace.tokens)
            panels = args[3].numel() if routed else 1
            codes = panels * layer.n * layer.k
            traffic = x.nbytes + y.nbytes + (codes + codes // 4096 if routed and layer.compact else 2 * codes)
            key = (name, "SME2", f"{layer.k}x{layer.n}", 2 * useful * layer.n * layer.k)
            return trace.call(key, original, args, {}, traffic)

        return timed

    def norm(layer, name):
        original = layer.forward
        gated = isinstance(layer, hf.Qwen4MoeTextRMSNormGated)

        def timed(x, *args):
            count = x.numel()
            groups = count // (getattr(layer, "group_size", None) or x.shape[-1])
            # Squares, reduction, divide, epsilon, rsqrt, rescale and weight.
            work = 4 * count + 2 * groups + (count if gated else layer.weight.numel())
            return trace.call(
                (name, "torch", "RMS", work), original, (x, *args), {}, 2 * x.nbytes + layer.weight.nbytes + sum(a.nbytes for a in args)
            )

        return timed

    def embedding(module, name):
        original = module.forward

        def timed(x):
            scale = x.numel() * module.width if isinstance(module, ShardedEmbedding) else 0
            return trace.call(
                (name, "torch", "lookup", scale),
                original,
                (x,),
                {},
                x.nbytes + (3 * scale if scale else 2 * x.numel() * module.weight.shape[-1] * module.weight.element_size()),
            )

        return timed

    rope = hf.apply_rotary_pos_emb

    def timed_rope(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        vectors = q.numel() // q.shape[-1]
        if k is not None:
            vectors += k.numel() // k.shape[-1]
        name = "self_attn.rope" if k is not None else "self_attn.indexer.rope"
        work = 3 * vectors * cos.shape[-1]
        return trace.call(
            (name, "torch", "rotary", work),
            rope,
            (q, k, cos, sin, unsqueeze_dim),
            {},
            2 * (q.nbytes + (k.nbytes if k is not None else 0)) + cos.nbytes + sin.nbytes,
        )

    with ExitStack() as stack:

        def replace(obj, attr, fn):
            stack.enter_context(patch.object(obj, attr, fn))

        for path, layer in model.named_modules():
            name = label(path)
            if isinstance(layer, (torch.nn.Linear, hf.Qwen4MoeTextTopKRouter)):
                weights[id(layer.weight)] = name
            elif isinstance(layer, (DenseDecode, Projection)):
                replace(layer, "kernel", projection_timer(trace, name, layer.n, layer.k, layer.kernel))
            elif isinstance(layer, delta.DeltaDecode):
                replace(layer, "kernel", recurrence(layer))
                if layer.sequence is not None:
                    replace(layer, "sequence", sequence_timer(layer))
            elif isinstance(layer, (PanelLinear, PanelExperts)):
                for attr in ("prompt", "single"):
                    if getattr(layer, attr) is not None:
                        replace(layer, attr, mopa_timer(layer, name, attr))
            elif isinstance(layer, (hf.Qwen4MoeTextRMSNorm, hf.Qwen4MoeTextRMSNormGated)):
                replace(layer, "forward", norm(layer, name))
            elif isinstance(layer, (ShardedEmbedding, torch.nn.Embedding)):
                replace(layer, "forward", embedding(layer, name))

        replace(kernels, "projection", grouped)
        replace(F, "linear", timed_linear)
        replace(torch, "matmul", timed_attention)
        replace(delta, "causal_silu", timed_conv)
        replace(delta, "cached_conv", timed_cached_conv)
        replace(hf, "apply_rotary_pos_emb", timed_rope)
        yield


def summarize(runs):
    rows = []
    for key in sorted(runs[0]):
        counts, samples, work, traffic = zip(*(run[key] for run in runs), strict=True)
        if len(set(counts)) != 1 or len(set(work)) != 1 or len(set(traffic)) != 1:
            raise ValueError(f"Call count or work changed for {key}")
        ns = statistics.median(samples)
        phase, name, impl, detail = key
        rows.append(
            dict(
                phase=phase,
                operator=name,
                impl=impl,
                detail=detail,
                calls=counts[0],
                flops=work[0],
                bytes_model=traffic[0],
                best_gflops=work[0] / min(samples) if min(samples) and work[0] else None,
                time_ms=ns / 1e6,
                gflops=work[0] / ns if ns and work[0] else None,
                samples_ns=samples,
            )
        )
    return rows


def check_work(data, config, prefill, decode):
    for phase, tokens in (("prefill", prefill), ("decode", decode)):
        flops = defaultdict(int)
        for (step, name, impl, _), (_, _, work, _) in data.items():
            if step == phase and impl != "subgroup":
                flops[name] += work
        routed = tokens * config.num_hidden_layers * config.num_experts_per_tok
        down = 2 * routed * config.hidden_size * config.moe_intermediate_size
        delta_work = delta_flops(config.linear_num_value_heads, config.linear_value_head_dim)
        n_full = config.num_hidden_layers - config.layer_types.count("linear_attention")
        pairs = prefill**2 if phase == "prefill" else decode * prefill + decode * (decode + 1) // 2
        attn = 2 * pairs * config.num_attention_heads * config.head_dim * n_full
        expected = {
            "mlp.experts.down": down,
            "mlp.experts.gate_up": down * 2,
            "linear_attn.gated_delta": tokens * config.layer_types.count("linear_attention") * delta_work,
            "lm_head": 2 * (1 if phase == "prefill" else decode) * config.hidden_size * config.vocab_size,
            "self_attn.QK": attn,
            "self_attn.AV": attn,
        }
        for name, value in expected.items():
            if flops[name] != value:
                raise ValueError(f"{phase} {name} got {flops[name]}, expected {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--backend", choices=("sme", "sme-expanded", "sme-mopa", "sme-mopa-expanded"), default="sme")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, help="JSON from a previous run for identical token replay")
    parser.add_argument("--aten", action="store_true", help="Also collect a separate primitive-level profile")
    args = parser.parse_args()
    if min(args.tokens - 1, args.threads, args.repeats) < 1:
        parser.error("Use at least two tokens and positive thread and repeat counts")
    torch.set_num_threads(args.threads)
    engine = Engine(args.model, args.backend)
    inputs = engine.encode(args.prompt)
    teacher = None
    if args.teacher:
        ref = json.loads(args.teacher.read_text())
        if ref["input_ids"] != inputs[0].tolist() or len(ref["teacher"]) != args.tokens:
            parser.error("Teacher prompt or token count mismatch")
        teacher = ref["teacher"]
    warm, _ = engine.run(inputs, args.tokens, teacher=teacher, ignore_eos=True)
    teacher = teacher or warm.ids
    report = dict(
        backend=args.backend,
        torch_version=torch.__version__,
        threads=args.threads,
        prompt=args.prompt,
        input_ids=inputs[0].tolist(),
        teacher=teacher,
        predictions=warm.ids,
        prefill_tokens=inputs.shape[1],
        decode_steps=args.tokens - 1,
        repeats=args.repeats,
    )
    print("Warmup", warm.text, warm.prefill_s, warm.decode_s, flush=True)
    timings = []
    for _ in range(args.repeats):
        baseline, _ = engine.run(inputs, args.tokens, teacher=teacher)
        timings.append([baseline.prefill_s, baseline.decode_s])
    report["baseline_s"] = timings

    profile_replay(engine, inputs, report, args.out, args.aten)


def profile_replay(engine, inputs, report, path, aten=False):
    teacher = report["teacher"]
    for kind in ["operators", "aten"] if aten else ["operators"]:
        runs = []
        elapsed = []
        trace = Trace()
        with ExitStack() as stack:
            stack.enter_context(engine.model.register_forward_pre_hook(trace.begin_step, with_kwargs=True))
            if kind == "operators":
                stack.enter_context(instrument(engine.model, trace))
            else:
                from .profile_aten import PrimitiveProfile

                stack.enter_context(PrimitiveProfile(trace))
            for _ in range(report["repeats"]):
                trace.data.clear()
                result, _ = engine.run(inputs, len(teacher), teacher=teacher)
                if result.ids != report["predictions"]:
                    raise ValueError("Profiled predictions changed")
                elapsed.append([result.prefill_s, result.decode_s])
                data = dict(trace.data)
                if kind == "operators":
                    check_work(data, engine.model.config, inputs.shape[1], len(teacher) - 1)
                if runs and data.keys() != runs[0].keys():
                    raise ValueError("Operator set changed")
                runs.append(data)
                print(kind, len(data), elapsed[-1], flush=True)
        report[kind] = summarize(runs)
        report[kind + "_s"] = elapsed
        path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
