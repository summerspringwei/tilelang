"""Measure greedy cached steps with independent histories, excluding prefill and capture."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from ..checkpoint import DEFAULT_MODEL
from ..engine import Engine
from ..quant.program import QuantProgram, DENSE
from .program import BatchProgram


TOPICS = ["science", "history", "music", "biology", "computers", "math", "art", "physics"]
DIVERSE = [
    "Name five countries in South America.",
    "Write a poem about the ocean.",
    "Describe the history of ancient Greece.",
    "How can I learn Python programming?",
    "List the ingredients for chocolate cake.",
    "Give me some tips for running.",
    "Translate good morning into five languages.",
    "Write a short story about dragons.",
]
MOE = "mlp.experts.grouped"


def prefill(engine, diverse):
    prompts = DIVERSE if diverse else [f"Write a short essay about {w}." for w in TOPICS]
    ids = [engine.encode(p) for p in prompts]
    if len({x.numel() for x in ids}) != 1:
        raise ValueError("Tokenizer changed the fixed-length workload")
    rows = [engine.model(input_ids=x) for x in ids]
    return [x[0].tolist() for x in ids], [x.cache for x in rows], [engine.model.select_token(x.logits[0, -1]) for x in rows]


def reference(plan, caches, first, steps, repeats):
    # Each request runs at its own precision, without forcing a common continuation.
    golden = []
    samples = []
    for cache, start in zip(caches, first, strict=True):
        plan.reset(cache)
        rows = []
        token = start
        for _ in range(steps):
            token = plan.step(token)
            rows.append((token, plan.logits.clone()))
        golden.append(rows)
        elapsed = []
        for _ in range(repeats):
            plan.reset(cache)
            token = start
            begin = perf_counter()
            for _ in range(steps):
                token = plan.step(token)
            elapsed.append((perf_counter() - begin) * 1000 / steps)
        samples.append(elapsed)
    return golden, samples


def weights(base):
    sizes = Counter()
    quant = isinstance(base, QuantProgram)
    per_expert = None
    for i, (name, owner) in enumerate(zip(base.labels, base.owners, strict=True)):
        if base.table[20 * i] < 3:
            continue
        args = owner[1]
        if name == MOE:
            value = sum(t[0].nbytes for t in args[1:5])
            if per_expert is not None and value != per_expert:
                raise ValueError("Inconsistent expert geometry")
            per_expert = value
        elif quant and name in DENSE:
            sizes[name] += args[1].nbytes + args[2].nbytes
        elif (
            len(args) == 4
            and isinstance(args[1], torch.Tensor)
            and args[1].ndim == 3
            and args[1].dtype == torch.bfloat16
            and isinstance(args[-1], int)
        ):
            sizes[name] += args[1].nbytes
    return dict(sizes), per_expert


def verify(plan, caches, first, golden, steps):
    plan.reset(caches)
    tokens = first
    reads = Counter()
    route_ids = [owner[1][5] for label, owner in zip(plan.labels, plan.owners, strict=True) if label == MOE]
    for j in range(steps):
        tokens = plan.step(tokens)
        for i, idx in enumerate(tokens):
            ref, y = golden[i][j]
            logits = plan.logits[i]
            if ref != idx or not torch.isfinite(logits).all() or not torch.equal(logits.view(torch.int16), y.view(torch.int16)):
                raise ValueError(f"Mismatch at batch {plan.batch}, row {i}, step {j}")
        for ids in route_ids:
            for count in Counter(ids.tolist()).values():
                reads[count] += 1
    return reads


def measure(plan, caches, first, golden, steps, repeats, baseline):
    hist = verify(plan, caches, first, golden, steps)
    sizes, per_expert = weights(plan.plans[0].base)
    # Each group of up to four routes reads one full panel set.
    jobs = sum(((n + 3) // 4) * count for n, count in hist.items())
    sizes[MOE] = per_expert * jobs / steps
    ms = []
    profiles = []
    for trial in range(repeats):
        for timed in (False, True) if trial % 2 else (True, False):
            plan.reset(caches)
            tokens = first
            if timed:
                with plan.timed() as times:
                    for _ in range(steps):
                        tokens = plan.step(tokens)
                profile = Counter()
                for name, ns in zip(plan.labels, map(sum, zip(*times, strict=True)), strict=True):
                    profile[name] += ns / (1e6 * steps)
                profiles.append(profile)
            else:
                begin = perf_counter()
                for _ in range(steps):
                    tokens = plan.step(tokens)
                ms.append((perf_counter() - begin) * 1000 / steps)
    stage_ms = {k: median(p[k] for p in profiles) for k in profiles[0]}
    bandwidth = {k: v / (stage_ms[k] * 1e6) for k, v in sizes.items()}
    batch = plan.batch
    serial = sum(median(row) for row in baseline[:batch])
    return dict(
        batch=batch,
        step_ms=ms,
        median_ms=median(ms),
        tokens_s=batch * 1000 / median(ms),
        serial_ms=serial,
        speedup=serial / median(ms),
        checked_logits=batch * steps,
        expert_multiplicity=dict(hist),
        expert_jobs_per_step=jobs / steps,
        bytes_per_step=sizes,
        stage_ms=stage_ms,
        weight_GB_s=bandwidth,
        combined_GB_s=sum(sizes.values()) / median(sum(p[k] for k in sizes) for p in profiles) / 1e6,
    )


@torch.inference_mode()
def sweep(engine, out, steps=8, repeats=3, diverse=False):
    ids, caches, first = prefill(engine, diverse)
    base = engine.model.program
    if steps < 1 or repeats < 1 or caches[0].position + steps > base.capacity:
        raise ValueError("Invalid replay length or repeat count")
    golden, serial = reference(base, caches, first, steps, repeats)
    report = dict(
        torch_version=torch.__version__,
        threads=torch.get_num_threads(),
        backend="sme-mega-q4" if isinstance(base, QuantProgram) else "sme-mega-wide",
        steps=steps,
        repeats=repeats,
        input_ids=ids,
        token_ids=[[t] + [i for i, _ in row] for t, row in zip(first, golden, strict=True)],
        serial_step_ms=serial,
        results=[],
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    for b in (8,) if diverse else range(1, 9):
        plan = BatchProgram(engine.model, b)
        row = measure(plan, caches[:b], first[:b], golden, steps, repeats, serial)
        report["results"].append(row)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print("MEASURE", report["backend"], b, row["tokens_s"], row["combined_GB_s"], row["weight_GB_s"][MOE], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--backend", choices=("sme-mega-wide", "sme-mega-q4"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--diverse", action="store_true", help="Run only B=8 on eight different tasks")
    args = parser.parse_args()
    torch.set_num_threads(4)
    sweep(Engine(args.model, args.backend), args.out, args.steps, args.repeats, args.diverse)


if __name__ == "__main__":
    main()
