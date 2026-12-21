"""Replay identical tokens and compare logits, prefill and decode in separate processes."""

import argparse
import json
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import tempfile
import time

import torch

from .checkpoint import BACKENDS, DEFAULT_MODEL
from .engine import Engine


def measure(args, backend, scratch):
    torch.set_num_threads(args.threads)
    t = time.perf_counter()
    engine = Engine(args.model, backend, fast_decode=not args.baseline_decode)
    load_s = time.perf_counter() - t
    inputs = engine.encode(args.prompt)
    fixed = scratch / "teacher.pt"
    teacher = None
    if fixed.exists():
        reference = torch.load(fixed, map_location="cpu", weights_only=True)
        teacher = reference["ids"]
        torch.testing.assert_close(inputs, reference["inputs"])
    result, scores = engine.run(inputs, args.tokens, teacher=teacher, collect=True, ignore_eos=True)
    logits = torch.stack(scores)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    if teacher is None:
        teacher = result.ids
        reference = {"ids": teacher, "logits": logits, "inputs": inputs}
        torch.save(reference, fixed)
    ref = reference["logits"]
    cos = torch.nn.functional.cosine_similarity(logits, ref, dim=-1)
    match = (logits.argmax(-1) == ref.argmax(-1)).sum().item()
    top5 = (logits.topk(5).indices == ref.argmax(-1, keepdim=True)).any(-1).sum().item()
    measurements = []
    for _ in range(args.repeats):
        output, _ = engine.run(inputs, args.tokens, teacher=teacher)
        measurements.append([output.prefill_s, output.decode_s])
    prefill = statistics.median(x[0] for x in measurements)
    decode = statistics.median(x[1] for x in measurements)
    record = {
        "backend": backend,
        "load_s": load_s,
        "fast_decode": backend.startswith(("sme-mopa", "sme-fused", "sme-native", "sme-mega")) and not args.baseline_decode,
        "prompt_tokens": inputs.shape[1],
        "decode_steps": args.tokens - 1,
        "threads": args.threads,
        "samples_s": measurements,
        "prefill_s": prefill,
        "decode_s": decode,
        "prefill_tok_s": inputs.shape[1] / prefill,
        "decode_tok_s": (args.tokens - 1) / decode,
        "cosine_mean": cos.mean().item(),
        "cosine_min": cos.min().item(),
        "top1_matches": match,
        "top5_matches": top5,
        "total_logits": args.tokens,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3),
        "greedy_reference": engine.tokenizer.decode(teacher, skip_special_tokens=True),
    }
    if backend.startswith(("sme-native", "sme-mega")):
        record["native_replay"] = inputs.numel() + args.tokens - 1 <= engine.model.program.capacity
    print(json.dumps(record, indent=2), flush=True)
    (scratch / f"{backend}.json").write_text(json.dumps(record))
    if args.profiles and backend.startswith("sme"):
        if backend.startswith(("sme-native", "sme-mega")) and inputs.numel() + args.tokens - 1 <= engine.model.program.capacity:
            from .native.profile import profile_replay
        elif backend.startswith(("sme-fused", "sme-native", "sme-mega")):
            from .fused.profile import profile_replay
        else:
            from .profile_ops import profile_replay

        args.profiles.mkdir(parents=True, exist_ok=True)
        report = dict(
            backend=backend,
            fast_decode=record["fast_decode"],
            torch_version=torch.__version__,
            threads=args.threads,
            prompt=args.prompt,
            input_ids=inputs[0].tolist(),
            teacher=teacher,
            predictions=result.ids,
            prefill_tokens=inputs.shape[1],
            decode_steps=args.tokens - 1,
            repeats=args.repeats,
            baseline_s=measurements,
        )
        profile_replay(engine, inputs, report, args.profiles / (("baseline-" if args.baseline_decode else "") + f"{backend}.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=["torch", "sme"])
    parser.add_argument("--prompt", default="Count from one to twenty in digits, separated by commas.")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path)
    switches = parser.add_mutually_exclusive_group()
    switches.add_argument("--compare-decode", action="store_true", help="Replay baseline and fast schedules with shared reference logits.")
    switches.add_argument("--baseline-decode", action="store_true", help="Run the original single-task MOPA decode for comparison.")
    parser.add_argument("--profiles", type=Path, help="Save per-operator timings after each uninstrumented benchmark.")
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    parser.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.tokens - 1, args.threads, args.repeats) < 1 or len(set(args.backends)) != len(args.backends):
        parser.error("Use distinct backends, at least two tokens, positive thread and repeat counts")
    if args.baseline_decode and (args.worker or "").startswith(("sme-fused", "sme-native", "sme-mega")):
        parser.error("Select sme-mopa for the baseline decode schedule")
    if args.worker:
        measure(args, args.worker, args.scratch)
        return
    results = {"prompt": args.prompt, "reference": args.backends[0], "measurements": []}
    with tempfile.TemporaryDirectory() as temp:
        for backend in args.backends:
            modes = [True, False] if args.compare_decode and backend.startswith("sme-mopa") else [args.baseline_decode]
            for baseline in modes:
                flags = [opt for opt in sys.argv[1:] if opt not in ("--compare-decode", "--baseline-decode")]
                if baseline:
                    flags.append("--baseline-decode")
                subprocess.run([sys.executable, "-m", __spec__.name, *flags, "--worker", backend, "--scratch", temp], check=True)
                results["measurements"].append(json.loads((Path(temp) / f"{backend}.json").read_text()))
                if args.out:
                    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
