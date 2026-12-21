"""Compare repeated and rotating expert panels using one identical native schedule."""

import argparse
import ctypes
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from ..engine import Engine
from ..checkpoint import DEFAULT_MODEL
from ..mega.lower import generate
from ..mega.program import bind, compile_mega
from .benchmark import MOE, weights
from .program import BatchProgram


class ExpertProbe:
    """Replay the B=1 grouped stage once per layer. Only the panel addresses change."""

    def __init__(self, plan):
        indices = [i for i, name in enumerate(plan.labels) if name == MOE]
        self.owners = [plan.owners[i] for i in indices]
        self.labels = [MOE] * len(indices)
        flat = [v for i in indices for v in plan.table[20 * i : 20 * i + 20]]
        self.table = (ctypes.c_uint64 * len(flat))(*flat)
        self.small = type(self.table)(*flat)
        # A repeated valid ID exercises all eight route slots. Preserve the
        # original activations, scale format, output buffers and arithmetic.
        ids = self.owners[0][1][5]
        self.zero_ids = torch.zeros_like(ids)
        for j in range(len(indices)):
            start = 20 * j + 4
            self.small[start + 1 : start + 5] = self.table[5:9]
            self.small[start + 5] = self.zero_ids.data_ptr()
        self.nbytes = len(indices) * ids.numel() * weights(plan.plans[0].base)[1]
        source, _ = generate(self)
        bind(self, compile_mega(self, source))
        self.input = ctypes.c_int64()
        self.output = ctypes.c_int32()

    def elapsed(self, table):
        start = perf_counter_ns()
        rc = self.run(self.bound[0], table, 0, 1, ctypes.byref(self.input), 0, ctypes.byref(self.output), None)
        duration = perf_counter_ns() - start
        if rc != 0:
            raise RuntimeError(f"Expert probe failed at {rc}")
        return duration


@torch.inference_mode()
def compare(engine, rounds=31):
    plan = BatchProgram(engine.model, 1)
    pref = engine.model(input_ids=engine.encode("Write a short essay about science."))
    plan.reset([pref.cache])
    plan.step([engine.model.select_token(pref.logits[0, -1])])
    probe = ExpertProbe(plan)
    cases = {"rotating": probe.table, "one_expert": probe.small}
    samples = {name: [] for name in cases}
    for i in range(rounds + 12):
        for name in list(cases) if i % 2 else reversed(cases):
            ns = probe.elapsed(cases[name])
            if i >= 12:
                samples[name].append(ns)
    return dict(logical_bytes=probe.nbytes, samples_ns=samples, logical_GB_s={k: probe.nbytes / median(v) for k, v in samples.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--backend", choices=("sme-mega-wide", "sme-mega-q4"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(compare(Engine(args.model, args.backend)), indent=2))
