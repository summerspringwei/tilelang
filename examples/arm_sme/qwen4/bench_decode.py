"""Compare batch-one GEMV schedules using repeated reads of a large working set."""

import argparse
import json
from pathlib import Path
import statistics
from time import perf_counter_ns

import torch

from .decode import dense_mla, expert_gemv, pack_mla
from .kernels import require_sme
from .mopa import pack_panel, panel, routed_kernel


def measure(label, calls, weight_bytes):
    for call in calls:
        call()
    samples = []
    for _ in range(9):
        start = perf_counter_ns()
        for call in calls:
            call()
        samples.append((perf_counter_ns() - start) / len(calls))
    median = statistics.median(samples)
    print(label, round(median / 1000, 1), "us", round(weight_bytes / median, 1), "GB/s", flush=True)
    return dict(schedule=label, weight_bytes=weight_bytes, median_us=median / 1000, weight_gb_s=weight_bytes / median, samples_ns=samples)


def dense(n, k):
    x = torch.randn(1, k, dtype=torch.bfloat16)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    y = torch.empty(1, n, dtype=torch.bfloat16)
    ref = x.float() @ w.float().T
    dot = pack_panel(w, 64)
    mla = pack_mla(w)
    variants = {"torch": lambda: torch.mm(x, w.T, out=y)}
    for tasks in (1, 2, 4, 8):
        f = panel(n, k, tasks, decode=True)
        variants[f"dot-{tasks}"] = lambda f=f, t=tasks: f(x, dot, y, t)
        if n % (128 * tasks) == 0:
            for ahead, pipe in [(0, False), (0, True), (32, True)]:
                f = dense_mla(n, k, tasks, ahead, pipe)
                variants[f"mla-{tasks}-pipe{int(pipe)}-pf{ahead}"] = lambda f=f, t=tasks: f(x, mla, y, t)
    for call in variants.values():
        call()
        if not torch.nn.functional.cosine_similarity(ref, y.float()).item() > 0.9999:
            raise ValueError("Inaccurate BF16 output")
    return [measure(label, [call] * (2 if n > 20000 else 16), w.nbytes) for label, call in variants.items()]


def experts(n, k):
    e = 128
    x = torch.randn(8, k, dtype=torch.float16).view(torch.uint16)
    # Random finite E4M3FN codes already in the packed permutation.
    w = torch.randint(-126, 127, (e, n // 64, k // 2, 128), dtype=torch.int8)
    w.masked_fill_(w == -1, 0)
    sc = torch.rand(e, n // 128, k // 128)
    y = torch.empty(8, n)
    routes = torch.randperm(e, dtype=torch.int32).view(-1, 8).unbind()
    variants = {}
    for tasks in (1, 2, 4, 8):
        variants[f"dot-{tasks}"] = (routed_kernel(e, n, k, True, tasks, False), tasks)
        for ahead, pipe in [(0, False), (0, True), (16, True), (64, True)]:
            variants[f"za-{tasks}-pipe{int(pipe)}-pf{ahead}"] = (expert_gemv(e, n, k, tasks, ahead, pipe), tasks)
    expected = []
    for name, (fn, tasks) in variants.items():
        for i, ids in enumerate(routes):
            fn(x, w, sc, ids, y, tasks)
            if name == "dot-1":
                expected.append(y.clone())
            else:
                torch.testing.assert_close(y, expected[i], rtol=0, atol=0)
    results = []
    for name, (fn, tasks) in variants.items():
        calls = [lambda ids=ids, fn=fn, tasks=tasks: fn(x, w, sc, ids, y, tasks) for ids in routes]
        results.append(measure(name, calls, 8 * n * k))
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(7)
    require_sme()
    results = {}
    for label, fn, n, k in [
        ("gate_up", experts, 1024, 2048),
        ("down", experts, 2048, 512),
        ("qkvz", dense, 12288, 2048),
        ("lm_head", dense, 248320, 2048),
    ]:
        print(label, flush=True)
        results[label] = dict(n=n, k=k, variants=fn(n, k))
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
