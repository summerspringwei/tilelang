"""Build comparable roofline references for phase totals from profile_ops."""

import argparse
import csv
import json
from pathlib import Path
import re

# M4 Max 16 CPU / 40 GPU core Mac Studio, peak shared unified memory bandwidth.
BANDWIDTH = 546.0


def compute_key(backend, row, fast_decode=False):
    name = row["operator"]
    detail = row["detail"]
    if row["impl"] in ("SME2", "subgroup"):
        if fast_decode and re.fullmatch(r"\d+x\d+", detail):
            k, n = map(int, detail.split("x"))
            if name == "lm_head" or (row["phase"] == "decode" and (name.startswith("mlp.experts.") or k * n >= 4096 * 2048)):
                # The existing DOT calibration covers one task only.
                return None
        if name == "linear_attn.conv_silu":
            return None
        if name == "lm_head":
            return "sme_bfloat16"  # Only the final prompt position is projected.
        if name == "linear_attn.gated_delta":
            if backend.startswith("sme-mopa") and row["phase"] == "prefill":
                return None  # Several workers, no matching single-thread MLA calibration.
            return "sme_float32"
        if backend.startswith("sme-mopa") and row["phase"] == "prefill":
            k, n = map(int, detail.split("x"))
            routed = name.startswith("mlp.experts.")
            workers = 4 if routed or (k * n >= 4096 * 2048 and n % 256 == 0) else 1
            # Eight routes per token for this checkpoint. Short prompts use DOT.
            if routed and row["flops"] // (2 * k * n * row["calls"]) < 8 * 8:
                return "sme_float16" if backend == "sme-mopa" else "sme_bfloat16"
            dtype = "float16" if routed and backend == "sme-mopa" else "bfloat16"
            return f"mopa_{dtype}_{workers}"
        if backend in ("sme", "sme-mopa") and name.startswith("mlp.experts."):
            return "sme_float16"
        return "sme_bfloat16"
    if re.fullmatch(r"\d+x\d+", detail) or name in ("self_attn.QK", "self_attn.AV"):
        return "mm_bfloat16"
    if name == "self_attn.indexer.scores":
        return "mm_float32"
    if name in ("aten.matmul.default", "aten.linear.default", "aten.mm.default", "aten.bmm.default"):
        return "mm_" + detail
    return None


def estimate(backend, row, calibration, fast_decode=False):
    key = compute_key(backend, row, fast_decode)
    cap = calibration[key]["best_gflops"] if key else None
    traffic = row["bytes_model"]
    intensity = row["flops"] / traffic if traffic and row["flops"] else None
    bandwidth = calibration["sme_read" if row["impl"] in ("SME2", "subgroup") else "torch_read"]["best_gb_s"]
    spec = BANDWIDTH * intensity if intensity else None
    roof = min(spec, cap) if spec and cap else spec
    local = min(bandwidth * intensity, cap) if intensity and cap else None
    return dict(
        backend=backend,
        **row,
        flop_per_byte=intensity,
        dram_gflops=spec,
        compute_reference=key,
        compute_gflops=cap,
        model_gflops=roof,
        best_percent=100 * row["best_gflops"] / roof if roof else None,
        local_stream_gflops=local,
    )


def markdown(rows, profiles):
    """Display the full named-operator comparison without an HTML viewer."""
    method = "MOPA.md" if profiles[0]["backend"] == "sme-mopa" else "PROFILING.md"
    if profiles[0].get("fast_decode"):
        method = "DECODE.md"
    text = [
        "# Qwen4 operator throughput on the M4 Max",
        "",
        "Each cell shows **best / median / modeled reference** in GFLOP/s across the matched replays. "
        "The left pair of columns uses compact FP8 experts, the right pair uses expanded BF16. "
        "S indicates TileLang SME2 and T indicates PyTorch. A dash marks an omitted operator or an operation without counted floating-point arithmetic.",
        "",
        "The model combines a measured compute reference with a theoretical bandwidth limit. "
        "For operations without a compute calibration, it shows only the bandwidth limit. "
        f"Percentages above 100% are possible. See the [method and limitations](../{method}), "
        "[interactive table](operators.html) and [timings and counts](operators.csv).",
        "",
        "| Operator | Compact prefill | Compact decode | Expanded prefill | Expanded decode |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    named = {(r["operator"], r["backend"], r["phase"]): r for r in rows if r["impl"] in ("torch", "SME2")}

    def fmt(value):
        return f"{value:.2f}" if value >= 1 else f"{value:.3g}"

    for name in sorted({key[0] for key in named}):
        cells = [f"`{name}`"]
        for profile in profiles:
            for phase in ("prefill", "decode"):
                row = named.get((name, profile["backend"], phase))
                if row is None:
                    cells.append("—")
                    continue
                prefix = "S" if row["impl"] == "SME2" else "T"
                values = [row[k] for k in ("best_gflops", "gflops", "model_gflops")]
                cells.append(prefix + " " + (" / ".join(map(fmt, values)) if values[0] else "—"))
        text.append("| " + " | ".join(cells) + " |")
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("expanded", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panels", type=Path, help="Arithmetic calibration from bench_mopa for MOPA profiles")
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())
    profiles = [json.loads(p.read_text()) for p in (args.compact, args.expanded)]
    modes = [p["backend"] for p in profiles]
    if modes == ["sme-mopa", "sme-mopa-expanded"]:
        if not args.panels:
            parser.error("The MOPA profiles need --panels for instruction-specific references")
        calibration.update({"mopa_" + k: v for k, v in json.loads(args.panels.read_text())["arithmetic"].items()})
    elif modes != ["sme", "sme-expanded"]:
        parser.error("Pass a compact and expanded profile from the same kernel family")
    for field in ("input_ids", "teacher", "threads", "decode_steps", "repeats"):
        if profiles[0][field] != profiles[1][field]:
            raise ValueError(f"Unpaired {field}")
    rows = []
    for profile in profiles:
        for kind in ("operators", "aten"):
            for record in profile.get(kind, []):
                row = estimate(profile["backend"], record, calibration, profile.get("fast_decode", False))
                samples = row.pop("samples_ns")
                row.update({f"run_{i + 1}_ns": x for i, x in enumerate(samples)})
                rows.append(row)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "operators.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    (args.out / "README.md").write_text(markdown(rows, profiles))
    template = Path(__file__).with_name("operators.html.in").read_text()
    if modes[0] == "sme-mopa":
        template = template.replace('value="sme"', 'value="sme-mopa"').replace('value="sme-expanded"', 'value="sme-mopa-expanded"')
        template = template.replace('<option value="subgroup">Expert group breakdown</option>', "")
        template = template.replace(
            "Subgroups split the compact prefill rows by tokens sharing a weight panel.",
            "MOPA counts useful rows only. Grouping and packing are included in full-model timing.",
        )
    if not any(p.get("aten") for p in profiles):
        template = template.replace('<option value="ATen">ATen primitives</option>', "")
        template = template.replace(
            "ATen covers a separate diagnostic replay with higher dispatch overhead. Do not add those views together. ", ""
        )
    data = dict(
        rows=rows,
        cal=calibration,
        prefill=profiles[0]["prefill_tokens"],
        decode=profiles[0]["decode_steps"],
        repeats=profiles[0]["repeats"],
        threads=profiles[0]["threads"],
    )
    (args.out / "operators.html").write_text(template.replace("/*DATA*/", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")))


if __name__ == "__main__":
    main()
