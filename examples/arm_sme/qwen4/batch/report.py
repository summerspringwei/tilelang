"""Export timings and logical weight traffic for all measured batch sizes."""

import argparse
import csv
import json
from pathlib import Path


def export(folder):
    with (folder / "operators.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "format",
                "batch",
                "stage",
                "ms_per_step",
                "ms_per_token",
                "profile_percent",
                "weight_bytes_per_step",
                "logical_weight_GB_s",
                "percent_of_284",
            ]
        )
        for name in ("fp8", "q4"):
            data = json.loads((folder / f"{name}.json").read_text())
            for row in data["results"]:
                total = sum(row["stage_ms"].values())
                b = row["batch"]
                for op, ms in row["stage_ms"].items():
                    value = row["weight_GB_s"].get(op)
                    writer.writerow(
                        [
                            name,
                            b,
                            op,
                            round(ms, 6),
                            round(ms / b, 6),
                            round(100 * ms / total, 4),
                            row["bytes_per_step"].get(op, ""),
                            "" if value is None else round(value, 3),
                            "" if value is None else round(100 * value / 284, 2),
                        ]
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    export(parser.parse_args().folder)
