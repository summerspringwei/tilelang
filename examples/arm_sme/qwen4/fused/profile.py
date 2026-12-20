"""Measure the disjoint operator groups of the fused single-request executor."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from torch.utils._python_dispatch import TorchDispatchMode

from . import model


class DispatchCounts(TorchDispatchMode):
    """Record host tensor operations outside the timing windows."""

    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[str(func)] += 1
        return func(*args, **(kwargs or {}))


def profile_replay(engine, inputs, report, path):
    # Scope instrumentation to the benchmark subprocess. Tally calls at the
    # model boundary only, so nested projections never count twice.
    phase = "prefill"
    elapsed = defaultdict(int)
    runs = []

    def step(module, args, kwargs):
        nonlocal phase
        phase = "prefill" if kwargs["cache"] is None else "decode"

    def timed(label, fn):
        def measure(*args, **kwargs):
            start = perf_counter_ns()
            result = fn(*args, **kwargs)
            elapsed[phase, label] += perf_counter_ns() - start
            return result

        return measure

    def factory(name, fn):
        def create(*args):
            return timed(name, fn(*args))

        return create

    with ExitStack() as stack:
        stack.enter_context(engine.model.register_forward_pre_hook(step, with_kwargs=True))
        for name in ("ple", "mix", "inject", "linear_attention", "full_attention", "mlp", "project"):
            label = "lm_head" if name == "project" else name
            stack.enter_context(patch.object(model, name, timed(label, getattr(model, name))))
        for name in ("angles", "embed"):
            stack.enter_context(patch.object(model, name, factory(name, getattr(model, name))))
        stack.enter_context(patch.object(engine.model, "best", timed("argmax", engine.model.best)))
        for _ in range(report["repeats"]):
            elapsed.clear()
            result, _ = engine.run(inputs, len(report["teacher"]), teacher=report["teacher"])
            if result.ids != report["predictions"]:
                raise ValueError("Profiling changed model predictions")
            runs.append(dict(elapsed))
    report["stages"] = []
    for phase, name in sorted(runs[0]):
        samples = [run[phase, name] for run in runs]
        report["stages"].append(dict(phase=phase, operator=name, time_ms=median(samples) / 1e6, samples_ns=samples))
    # Cover the prefill and first cached token with a fresh cache.
    with DispatchCounts() as audit:
        traced, _ = engine.run(inputs, 2, teacher=report["teacher"])
    if traced.ids != report["predictions"][:2]:
        raise ValueError("Tracing changed model predictions")
    report["aten_prefill_and_one_decode"] = audit.counts
    path.write_text(json.dumps(report, indent=2) + "\n")
