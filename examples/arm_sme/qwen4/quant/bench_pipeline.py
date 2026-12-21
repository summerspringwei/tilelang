"""Compare two Q4 schedules on the same packed weights and teacher tokens."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import torch

from ..checkpoint import DEFAULT_MODEL
from ..engine import Engine
from .benchmark import BASE, Q4, paired
from .program import DENSE, QuantProgram


class SharedPanels(QuantProgram):
    """Reuse the first capture's immutable panels in the second capture."""

    def __init__(self, model, cache, pipeline):
        self.cache = cache
        super().__init__(model, pipeline=pipeline)

    def _pack(self, w, bits, scales=None):
        key = (w.data_ptr(), bits, scales.data_ptr() if scales is not None else None)
        if key not in self.cache:
            self.cache[key] = super()._pack(w, bits, scales)
        else:
            self.panel_bytes += sum(t.nbytes for t in self.cache[key])
        return self.cache[key]


def traffic(plan):
    """Count logical weights and scales accessed by each family in one step."""
    stages = Counter()
    sizes = dict(routed_experts=0, linear_projections=0, vocabulary=0)
    for label, owner in zip(plan.labels, plan.owners, strict=True):
        if label == "mlp.experts.grouped":
            _, gu, sg, down, sd, ids, *_ = owner[1]
            stages[label] += ids.numel() * sum(t[0].nbytes for t in (gu, sg, down, sd))
            sizes["routed_experts"] = stages[label]
        elif label in DENSE:
            _, w, scales, *_ = owner[1]
            stages[label] += w.nbytes + scales.nbytes
            sizes["vocabulary" if label == "head" else "linear_projections"] += w.nbytes + scales.nbytes
        elif label.startswith("linear_attn.layer."):
            sizes["linear_projections"] += owner[1][1].nbytes
    return sizes, stages


@torch.inference_mode()
def compare(engine, reference, pipeline, repeats, out):
    if reference.labels != pipeline.labels or reference.metrics != pipeline.metrics:
        raise ValueError("The captured schedule changed")
    sizes, stages = traffic(reference)
    if (sizes, stages) != traffic(pipeline) or reference.panel_bytes != pipeline.panel_bytes:
        raise ValueError("Panel traffic changed")
    report = dict(
        torch_version=torch.__version__,
        workers=reference.metrics["workers"],
        bytes_per_token=sizes,
        stage_bytes_per_token=stages,
        target_gbs=284,
    )
    saved = json.loads((Path(__file__).parents[1] / "quant-results/comparison.json").read_text())
    original = engine.model.program
    try:
        for label in ("counting", "explanation"):
            sample = saved[label]
            inputs = torch.tensor([sample["input_ids"]])
            count = sample["cached_steps"] + 1
            teacher = sample["teacher"]
            # Reuse the existing randomized paired harness. Both variants are Q4.
            plans = {BASE: reference, Q4: pipeline}
            logits = []
            for plan in plans.values():
                engine.model.program = plan
                run, rows = engine.run(inputs, count, teacher=teacher, collect=True)
                logits.append(torch.stack(rows).view(torch.int32))
                if run.ids != sample["q4_ids"]:
                    raise ValueError("Q4 predictions changed")
            if not torch.equal(*logits):
                raise ValueError("Q4 logits differ")
            case = dict(sample, baseline_ids=sample["q4_ids"])
            raw = paired(engine, plans, case, repeats, detailed=True)
            row = dict(cached_steps=count - 1, identical_logits=True)
            for key, name in ((BASE, "reference"), (Q4, "pipeline")):
                stats = raw["variants"][key]
                stats["effective_gbs"] = {k: b / (stats["median_ms"][k] * 1e6) for k, b in sizes.items()}
                stats["stage_gbs"] = {k: b / (1e6 * median(t[k] for t in stats["stage_ms"])) for k, b in stages.items()}
                combined = median(sum(t[k] for k in sizes) for t in stats["profile_ms"])
                stats["effective_gbs"]["combined"] = sum(sizes.values()) / (combined * 1e6)
                row[name] = stats
                print(label, name, stats["tokens_s"], stats["effective_gbs"], flush=True)
            report[label] = row
    finally:
        engine.model.program = original
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected a positive repeat count")
    torch.set_num_threads(4)
    engine = Engine(args.model, BASE)
    cache = {}
    reference = SharedPanels(engine.model, cache, False)
    pipeline = SharedPanels(engine.model, cache, True)
    compare(engine, reference, pipeline, args.repeats, args.out)


if __name__ == "__main__":
    main()
