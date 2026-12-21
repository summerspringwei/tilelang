"""Measure eager decode launch costs using typed no-ops. Run in an isolated process."""

import argparse
from collections import Counter
from pathlib import Path
import json
import linecache
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

import torch
from torch.overrides import TorchFunctionMode
from tilelang.jit.kernel import JITKernel

from ..engine import Engine
from ..checkpoint import DEFAULT_MODEL
from .abi import signature, stubs


def sample(fn, args, kwargs, repeats, loops):
    fn(*args, **kwargs)
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        for _j in range(loops):
            fn(*args, **kwargs)
        times.append((perf_counter_ns() - start) / loops)
    return median(times)


def describe(x):
    if isinstance(x, torch.Tensor):
        return str(x.dtype).split(".")[-1] + "[" + ",".join(map(str, x.shape)) + "]"
    if isinstance(x, (tuple, list)):
        return "(" + ",".join(map(describe, x)) + ")"
    return str(x)


def site(frame):
    while frame and frame.f_globals.get("__name__", "").startswith("torch"):
        frame = frame.f_back
    return f"{Path(frame.f_code.co_filename).stem}.{frame.f_code.co_name}:{frame.f_lineno}"


def replay_trace(engine, inputs, token):
    """Take one shape trace. Never use the instrumented time as the latency."""
    state = engine.model(input_ids=inputs).cache
    step = torch.tensor([[token]])
    sequence = []
    counts = Counter()
    samples = {}
    weights = {p.data_ptr(): name for name, p in list(engine.model.named_buffers()) + list(engine.model.named_parameters()) if p.numel()}

    def record(kind, op, loc, fn, args, kwargs):
        shapes = describe(args) + str(kwargs)
        key = (kind, op, loc, shapes)
        if kind == "jit":
            sequence.append((key, fn))
        counts[key] += 1
        samples.setdefault(key, (fn, args, kwargs))

    original = JITKernel.__call__

    def launch(kernel, *args, **kwargs):
        caller = sys._getframe(1)
        label = caller.f_locals.get("label") if caller.f_code.co_name == "launch" else None
        if label:
            caller = caller.f_back
        expr = linecache.getline(caller.f_code.co_filename, caller.f_lineno).strip().split("(", 1)[0]
        if expr == "f" and caller.f_code.co_name == "ngrams":
            expr = "lookup"
        label = f"{Path(caller.f_code.co_filename).stem}.{label or expr}"
        # Disambiguate equal-size projections at different sites in a block.
        for arg in args[1:]:
            if isinstance(arg, torch.Tensor) and (name := weights.get(arg.data_ptr())) and name.endswith((".packed", ".weight")):
                parts = name.split(".")
                label = ".".join(parts[2:] if parts[0] == "layers" else parts)
                break
        record("jit", label, site(caller), kernel, args, kwargs)
        return original(kernel, *args, **kwargs)

    class Trace(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func.__name__
            if name in {
                "empty",
                "empty_like",
                "zeros",
                "full",
                "cat",
                "contiguous",
                "reshape",
                "view",
                "flatten",
                "chunk",
                "split",
                "__getitem__",
                "item",
                "__int__",
                "tolist",
                "unsqueeze",
            }:
                kind = (
                    "allocate"
                    if name in {"empty", "empty_like", "zeros", "full"}
                    else "copy"
                    if name == "cat" or (name == "contiguous" and not args[0].is_contiguous())
                    else "host"
                )
                record(kind, name, site(sys._getframe(1)), func, args, kwargs)
            return func(*args, **kwargs)

    with patch.object(JITKernel, "__call__", launch), Trace():
        out = engine.model(input_ids=step, cache=state)
        engine.model.select_token(out.logits[0, -1])
    return counts, samples, sequence


def measure_dispatch(engine, inputs, token, sequence, repeats):
    """Time real eager launches, excluding the inner ctypes call and kernel."""
    from contextlib import ExitStack

    samples = {}
    outer = []
    inner = []
    original = JITKernel.__call__

    def launch(kernel, *args, **kwargs):
        begin = perf_counter_ns()
        result = original(kernel, *args, **kwargs)
        outer.append((kernel, perf_counter_ns() - begin))
        return result

    def wrap(call):
        def measured(*args):
            begin = perf_counter_ns()
            result = call(*args)
            inner.append(perf_counter_ns() - begin)
            return result

        return measured

    step = torch.tensor([[token]])
    libs = {id(k.adapter.lib): k.adapter.lib for _, k in sequence}
    for _ in range(repeats):
        state = engine.model(input_ids=inputs).cache
        outer.clear()
        inner.clear()
        with ExitStack() as stack:
            for lib in libs.values():
                stack.enter_context(patch.object(lib, "call", wrap(lib.call)))
            stack.enter_context(patch.object(JITKernel, "__call__", launch))
            out = engine.model(input_ids=step, cache=state)
            engine.model.select_token(out.logits[0, -1])
        durations = Counter()
        for (key, expected), (k, total), native in zip(sequence, outer, inner, strict=True):
            if k is not expected:
                raise ValueError("Kernel order changed between repeated steps")
            durations[key] += total - native
        for key, duration in durations.items():
            samples.setdefault(key, []).append(duration)
    return {key: median(values) for key, values in samples.items()}


@torch.inference_mode()
def profile(engine, inputs, teacher, repeats=7, loops=100):
    counts, samples, sequence = replay_trace(engine, inputs, teacher[0])
    measured = measure_dispatch(engine, inputs, teacher[0], sequence, repeats)
    types = tuple(sorted({signature(fn) for fn, _, _ in samples.values() if isinstance(fn, JITKernel)}))
    null = stubs(types)
    rows = []
    totals = Counter()
    calls = Counter()
    for key, count in counts.items():
        kind, op, loc, shape = key
        fn, args, kwargs = samples[key]
        if kind == "jit":
            # Same Cython checks, dynamic sizes, ctypes marshalling and FFI,
            # without the actual kernel, streaming transition or worker fork.
            with patch.object(fn.adapter.lib, "call", null[signature(fn)]):
                ns = sample(fn, args, kwargs, repeats, loops)
                unchecked = sample(fn, args, dict(kwargs, skip_tensor_validation=True), repeats, loops)
        else:
            ns = sample(fn, args, kwargs, repeats, loops)
            unchecked = None
        rows.append(
            dict(
                kind=kind,
                op=op,
                site=loc,
                arguments=shape,
                observed_dispatch_ns=measured[key] / count if key in measured else None,
                calls=count,
                ns=ns,
                unchecked_ns=unchecked,
                us_per_token=ns * count / 1000,
            )
        )
        totals[kind] += ns * count / 1e6
        calls[kind] += count
    return dict(
        prompt_tokens=inputs.numel(),
        first_cached_token=teacher[0],
        repeats=repeats,
        loops=loops,
        calls=calls,
        estimated_ms_per_token=totals,
        observed_dispatch_ms=sum(measured.values()) / 1e6,
        rows=sorted(rows, key=lambda r: -r["us_per_token"]),
    )


def profile_replay(engine, inputs, report, path):
    """Sample native wall time including each kernel's parallel launch."""
    plan = engine.model.program
    runs = []
    for _ in range(report["repeats"]):
        with plan.timed() as samples:
            result, _ = engine.run(inputs, len(report["teacher"]), teacher=report["teacher"])
        if result.ids != report["predictions"] or len(samples) != report["decode_steps"]:
            raise ValueError("Native replay diverged or fell back")
        totals = Counter()
        for sample in samples:
            for name, ns in zip(plan.labels, sample, strict=True):
                totals[name] += ns
        runs.append(totals)
    report["native_commands_per_step"] = len(plan.labels)
    if hasattr(plan, "metrics"):
        report["megakernel_entries_per_step"] = plan.metrics["workers"]
        report["regions_per_step"] = plan.metrics["regions"]
    else:
        report["native_calls_per_step"] = len(plan.labels)
    report["decode"] = []
    for name, count in Counter(plan.labels).items():
        values = [r[name] / report["decode_steps"] for r in runs]
        report["decode"].append(dict(operator=name, calls_per_step=count, median_us=median(values) / 1000, ns_per_step=values))
    path.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    torch.set_num_threads(4)
    engine = Engine(args.model, "sme-fused")
    ref = json.loads((Path(__file__).parents[1] / "fused-results/sme-fused.json").read_text())
    inputs = torch.tensor([ref["input_ids"]])
    engine.run(inputs, 2, teacher=ref["teacher"])
    report = profile(engine, inputs, ref["teacher"])
    print(report["calls"], report["estimated_ms_per_token"])
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
