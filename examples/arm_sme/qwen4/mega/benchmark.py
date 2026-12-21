"""Paired full-model decode, correctness and empty-body dispatch measurements."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch

from ..checkpoint import DEFAULT_MODEL
from ..engine import Engine
from .lower import partition
from .probe import measure
from .program import MegaProgram


@torch.inference_mode()
def benchmark(engine, out, repeats):
    if repeats < 1:
        raise ValueError("Expected a positive repeat count")
    reference = json.loads((Path(__file__).parents[1] / "fused-results/sme-fused.json").read_text())
    ids = torch.tensor([reference["input_ids"]])
    teacher = reference["teacher"]
    count = len(teacher)
    model = engine.model
    native = model.program
    baseline = partition(native)[-1]
    plans = {"sme-native": native}
    variants = {
        "sme-native": dict(
            kernel_entries=baseline["entries"],
            wrapper_calls=baseline["wrappers"],
            parallel_dispatches=baseline["forks"],
            commands=baseline["commands"],
        )
    }
    for label in ("sme-mega", "sme-mega-wide"):
        start = perf_counter()
        plan = MegaProgram(model, wide=label.endswith("-wide"))
        plans[label] = plan
        metrics = plan.metrics
        variants[label] = dict(
            capture_compile_s=perf_counter() - start,
            kernel_entries=metrics["workers"],
            wrapper_calls=0,
            parallel_dispatches=0,
            commands=metrics["commands"],
            handoffs=metrics["forks"],
            regions=metrics["regions"],
            region_types=metrics["region_types"],
        )
    if any(ids.numel() + count - 1 > plan.capacity for plan in plans.values()):
        raise ValueError("Prompt would bypass native decode")
    for label, plan in plans.items():
        model.program = plan
        run, scores = engine.run(ids, count, teacher=teacher, collect=True)
        if run.ids != reference["predictions"]:
            raise ValueError(f"Predictions changed for {label}")
        logits = torch.stack(scores).view(torch.int32)
        if plan is native:
            expected = logits
        if not torch.equal(logits, expected):
            raise ValueError(f"Logits changed for {label}")
        variants[label].update(identical_logits=count, decode_s=[])
    order = list(plans)
    rng = Random(35)
    for _ in range(repeats):
        rng.shuffle(order)
        for label in order:
            model.program = plans[label]
            run, _ = engine.run(ids, count, teacher=teacher)
            if run.ids != reference["predictions"]:
                raise ValueError(f"Timed predictions changed for {label}")
            variants[label]["decode_s"].append(run.decode_s)
    for label, row in variants.items():
        row["tokens_s"] = (count - 1) / median(row["decode_s"])
        row["ms_per_token"] = 1000 / row["tokens_s"]
        print(label, row["tokens_s"], flush=True)
    for label, plan in list(plans.items())[1:]:
        cost = measure(native, plan)
        variants[label]["probe"] = cost
        print(label, "dispatch ratios", {k: v["ratio"] for k, v in cost.items()}, flush=True)
    prompt = "Describe why a hot metal rod expands in two sentences."
    for label, plan in plans.items():
        model.program = plan
        gen = engine.generate(prompt, max_new_tokens=96)
        if plan is native:
            greedy = gen.ids
        if gen.ids != greedy:
            raise ValueError(f"Greedy generation changed for {label}")
        variants[label].update(identical_greedy_ids=len(greedy), greedy_tokens_s=gen.decode_rate)
    model.program = native
    result = dict(
        torch_version=torch.__version__,
        threads=torch.get_num_threads(),
        prompt_ids=ids[0].tolist(),
        teacher=teacher,
        repeats=repeats,
        decode_steps=count - 1,
        greedy_prompt=prompt,
        greedy_ids=greedy,
        variants=variants,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(4)
    benchmark(Engine(args.model, "sme-native"), args.out, args.repeats)


if __name__ == "__main__":
    main()
