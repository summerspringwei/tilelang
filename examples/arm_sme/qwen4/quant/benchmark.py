"""Matched Qwen4 short-context decode on the original and quantized wide megakernels."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch

from ..checkpoint import DEFAULT_MODEL
from ..engine import Engine
from .program import QuantProgram, DENSE
from ..mega.lower import partition

BASE = "sme-mega-wide"
Q4 = "sme-mega-q4"


def family(name):
    if name == "mlp.experts.grouped":
        return "routed_experts"
    if name.startswith("linear_attn.layer."):
        return "linear_projections"
    if name in ("head", "argmax"):
        return "vocabulary"
    return "other"


def verify(baseline, quant):
    # Substituting one of two previously identical shapes can split a
    # deduplicated region type. Check the actual schedule at every boundary.
    def schedule(plan):
        _, layout, offsets, _ = partition(plan)
        return [(layout[i][0], len(layout[i][1])) for i in offsets]

    if baseline.labels != quant.labels or schedule(baseline) != schedule(quant):
        raise ValueError("Changed the captured schedule")
    changed = Counter()
    for i, (label, a, b) in enumerate(zip(baseline.labels, baseline.owners, quant.owners, strict=True)):
        opcode = baseline.table[20 * i]
        if opcode < 2:
            if quant.table[20 * i] != opcode:
                raise ValueError("Changed a copy command")
            continue
        replaced = a[0].get_kernel_source(False) != b[0].get_kernel_source(False)
        if replaced != (label in (*DENSE, "mlp.experts.grouped")):
            raise ValueError(f"Unexpected code substitution at {label}")
        if replaced:
            changed[label] += 1
    return changed


def quality(engine, plans, inputs, count, teacher=None):
    """Compare identical prefixes. Omit the shared prefill position from the metrics."""
    if inputs.numel() + count - 1 > min(p.capacity for p in plans.values()):
        raise ValueError("Would bypass the captured decoder")
    scores = []
    ids = []
    for name, plan in plans.items():
        engine.model.program = plan
        run, rows = engine.run(inputs, count, teacher=teacher, ignore_eos=True, collect=True)
        if teacher is None:
            teacher = run.ids
        if name == BASE:
            first = rows[0]
        if not torch.equal(first, rows[0]):
            raise ValueError("Prefill changed")
        ids.append(run.ids)
        scores.append(torch.stack(rows[1:]))
    a, b = scores
    if not torch.isfinite(b).all() or not torch.isfinite(a).all():
        raise ValueError("Non-finite logits")
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    kl = torch.nn.functional.kl_div(b.log_softmax(-1), a.softmax(-1), reduction="batchmean")
    return dict(
        input_ids=inputs[0].tolist(),
        teacher=teacher,
        baseline_ids=ids[0],
        q4_ids=ids[1],
        cached_steps=count - 1,
        matching_top1=sum(x == y for x, y in zip(ids[0][1:], ids[1][1:], strict=True)),
        cosine_mean=cos.mean().item(),
        cosine_min=cos.min().item(),
        mean_kl_nats=kl.item(),
        identical_prefill_logits=True,
    )


def paired(engine, plans, case, repeats, *, detailed=False):
    inputs = torch.tensor([case["input_ids"]])
    steps = case["cached_steps"]
    rng = Random(35)
    rows = {name: dict(decode_s=[], profile_ms=[]) for name in plans}
    # Separate instrumented runs from the decode-rate measurement.
    for _ in range(repeats):
        order = [(name, profile) for name in plans for profile in (False, True)]
        rng.shuffle(order)
        for name, profile in order:
            plan = plans[name]
            engine.model.program = plan
            row = rows[name]
            if profile:
                with plan.timed() as samples:
                    run, _ = engine.run(inputs, steps + 1, teacher=case["teacher"])
                if len(samples) != steps:
                    raise ValueError("Missing timing samples")
                total = Counter()
                stages = Counter()
                for sample in samples:
                    for label, ns in zip(plan.labels, sample, strict=True):
                        total[family(label)] += ns
                        if detailed and label in (*DENSE, "mlp.experts.grouped"):
                            stages[label] += ns
                if detailed:
                    row.setdefault("stage_ms", []).append({k: v / (steps * 1e6) for k, v in stages.items()})
                row["profile_ms"].append({k: v / (steps * 1e6) for k, v in total.items()})
            else:
                run, _ = engine.run(inputs, steps + 1, teacher=case["teacher"])
                row["decode_s"].append(run.decode_s)
            if run.ids != case["baseline_ids" if name == BASE else "q4_ids"]:
                raise ValueError(f"Non-repeatable {name} predictions")
    for row in rows.values():
        row["median_ms"] = {group: median(p[group] for p in row["profile_ms"]) for group in row["profile_ms"][0]}
        row["tokens_s"] = steps / median(row["decode_s"])
    speedups = {k: v / rows[Q4]["median_ms"][k] for k, v in rows[BASE]["median_ms"].items()}
    print("Speedups", speedups, "tokens/s", [row["tokens_s"] for row in rows.values()], flush=True)
    return dict(variants=rows, speedups=speedups)


@torch.inference_mode()
def benchmark(engine, out, repeats):
    if repeats < 1:
        raise ValueError("Expected a positive repeat count")
    model = engine.model
    start = perf_counter()
    quant = QuantProgram(model)
    build_s = perf_counter() - start
    collect(engine, quant, build_s, out, repeats)


@torch.inference_mode()
def collect(engine, quant, build_s, out, repeats):
    model = engine.model
    base = model.program
    changes = verify(base, quant)
    print("Packed", quant.panel_bytes, changes, build_s, flush=True)
    plans = {BASE: base, Q4: quant}
    report = dict(
        additional_panel_bytes=quant.panel_bytes,
        pack_capture_compile_s=build_s,
        torch_version=torch.__version__,
        threads=torch.get_num_threads(),
        repeats=repeats,
        commands=len(base.labels),
        changed_stages=changes,
        workers=quant.metrics["workers"],
        region_types={BASE: base.metrics["region_types"], Q4: quant.metrics["region_types"]},
    )
    try:
        ref = json.loads((Path(__file__).parents[1] / "fused-results/sme-fused.json").read_text())
        count = quality(engine, plans, torch.tensor([ref["input_ids"]]), len(ref["teacher"]), ref["teacher"])
        if count["baseline_ids"] != ref["predictions"]:
            raise ValueError("Reference changed")
        report["counting"] = dict(**count, **paired(engine, plans, count, repeats))
        prompt = "Describe why a hot metal rod expands in two sentences."
        rod = quality(engine, plans, engine.encode(prompt), 48)
        report["explanation"] = dict(prompt=prompt, **rod, **paired(engine, plans, rod, 3))
        report["greedy"] = []
        for text in ["What is the capital of France? Answer in one word.", "What is 12 times 7? Answer with just the number.", prompt]:
            item = {"prompt": text}
            for name, plan in plans.items():
                model.program = plan
                gen = engine.generate(text, max_new_tokens=96)
                item[name] = dict(text=gen.text, n_tokens=len(gen.ids), decode_rate=gen.decode_rate)
            report["greedy"].append(item)
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        model.program = base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(4)
    benchmark(Engine(args.model, BASE), args.out, args.repeats)


if __name__ == "__main__":
    main()
