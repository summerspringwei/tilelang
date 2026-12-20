"""Measure the disjoint operator groups of the fused single-request executor."""

from collections import defaultdict
from contextlib import ExitStack
import json
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from . import model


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
    path.write_text(json.dumps(report, indent=2) + "\n")
