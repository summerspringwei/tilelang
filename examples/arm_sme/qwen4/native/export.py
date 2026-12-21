"""Export per-call dispatch costs and native operator timings from benchmark JSON."""

import argparse
import csv
import json
from pathlib import Path


def export(folder):
    report = json.loads((folder / "dispatch.json").read_text())
    with (folder / "dispatch.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "kind",
                "operation",
                "site",
                "arguments",
                "calls_per_token",
                "isolated_ns_per_call",
                "unchecked_ns_per_call",
                "isolated_us_per_token",
                "observed_dispatch_ns_per_call",
                "observed_dispatch_us_per_token",
            ]
        )
        for r in report["rows"]:
            observed = r["observed_dispatch_ns"]
            writer.writerow(
                [
                    r["kind"],
                    r["op"],
                    r["site"],
                    r["arguments"],
                    r["calls"],
                    r["ns"],
                    r["unchecked_ns"],
                    r["us_per_token"],
                    observed,
                    round(observed * r["calls"] / 1000, 4) if observed is not None else None,
                ]
            )

    with (folder / "native.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["schedule", "operation", "calls_per_token", "median_us_per_token", "us_per_call"])
        for schedule in ("native_split", "native_grouped", "native"):
            data = json.loads((folder / (schedule + ".json")).read_text())
            for r in sorted(data["decode"], key=lambda r: -r["median_us"]):
                n = r["calls_per_step"]
                writer.writerow([schedule, r["operator"], n, round(r["median_us"], 5), round(r["median_us"] / n, 5)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    export(parser.parse_args().folder)
