"""Matched eager / native / grouped expert ablation on one loaded checkpoint."""

import argparse
import json
from pathlib import Path
from statistics import median
import random
import time

import torch

from ..checkpoint import DEFAULT_MODEL
from ..engine import Engine
from .profile import profile, profile_replay
from .program import ExpertSchedule, Program


@torch.inference_mode()
def benchmark(root, out, repeats):
    if repeats < 1:
        raise ValueError("Use at least one timed replay")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    reference = json.loads((Path(__file__).parents[1] / "fused-results/sme-fused.json").read_text())
    inputs = torch.tensor([reference["input_ids"]])
    teacher = reference["teacher"]
    count = len(teacher)
    start = time.perf_counter()
    engine = Engine(root, "sme-native")
    model = engine.model
    result = dict(
        load_s=time.perf_counter() - start,
        prompt=reference["prompt"],
        input_ids=inputs[0].tolist(),
        teacher=teacher,
        threads=4,
        torch_version=torch.__version__,
        decode_steps=count - 1,
        repeats=repeats,
        variants={},
    )
    plans = {
        "eager": None,
        "native_split": Program(model, schedule=None),
        "native_grouped": Program(model, schedule=ExpertSchedule(vector_route=False)),
        "native": model.program,
    }
    for label, plan in plans.items():
        model.program = plan
        run, scores = engine.run(inputs, count, teacher=teacher, collect=True)
        logits = torch.stack(scores)
        if plan is None:
            expected = logits
            if run.ids != reference["predictions"]:
                raise ValueError("Baseline predictions changed")
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        if run.ids != reference["predictions"]:
            raise ValueError(f"Changed predictions for {label}")
        result["variants"][label] = dict(logits_bit_exact=True, predictions=run.ids, samples_s=[])
    order = list(plans)
    rng = random.Random(35)
    for _ in range(repeats):
        rng.shuffle(order)
        for label in order:
            model.program = plans[label]
            run, _ = engine.run(inputs, count, teacher=teacher)
            if run.ids != reference["predictions"]:
                raise ValueError("Timed replay changed predictions")
            result["variants"][label]["samples_s"].append([run.prefill_s, run.decode_s])
    for label, row in result["variants"].items():
        row["median_prefill_s"] = median(v[0] for v in row["samples_s"])
        row["ms_per_token"] = median(v[1] for v in row["samples_s"]) * 1000 / (count - 1)
        row["tokens_s"] = 1000 / row["ms_per_token"]
        print(label, row["tokens_s"], flush=True)
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    for label, plan in plans.items():
        if plan is not None:
            model.program = plan
            report = dict(teacher=teacher, backend=label, repeats=repeats, predictions=run.ids, decode_steps=count - 1)
            profile_replay(engine, inputs, report, out / (label + ".json"))
    model.program = None
    costs = profile(engine, inputs, teacher)
    (out / "dispatch.json").write_text(json.dumps(costs, indent=2) + "\n")
    print("Dispatch", costs["observed_dispatch_ms"], flush=True)
    examples = []
    for prompt in [
        "What is the capital of France? Answer in one word.",
        "What is 12 times 7? Answer with just the number.",
        "Describe why a hot metal rod expands in two sentences.",
    ]:
        results = []
        for name in ("eager", "native"):
            model.program = plans[name]
            gen = engine.generate(prompt, max_new_tokens=96)
            results.append(gen)
        if results[0].ids != results[1].ids:
            raise ValueError("Greedy generation changed")
        examples.append(
            dict(
                prompt=prompt,
                text=gen.text,
                identical_ids=True,
                prompt_tokens=gen.prompt_tokens,
                ids=gen.ids,
                eager_tokens_s=results[0].decode_rate,
                native_tokens_s=gen.decode_rate,
            )
        )
        print(prompt, len(gen.ids), gen.decode_rate, flush=True)
    (out / "generation.json").write_text(json.dumps(examples, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    benchmark(args.model, args.out, args.repeats)


if __name__ == "__main__":
    main()
