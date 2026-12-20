"""Local arithmetic references for Qwen4. Run alone on a 512-bit SME2 host."""

import argparse
import json
from pathlib import Path
import statistics
from time import perf_counter_ns

import torch
import tilelang
from tilelang.arm_sme import language as T

from .kernels import require_sme


def register_kernel(dtype, iterations):
    """Cycle through 8 independent groups in ZA, retaining the results for validation."""

    def step(vectors, multiplier):
        for lane in range(4):
            for g in range(8):
                if dtype == "float32":
                    T.sme.mla(g, vectors, multiplier, lane=lane)
                else:
                    T.sme.dot(g, vectors, multiplier, lane=lane, dtype=dtype)

    @T.prim_func
    def main(Y: T.Tensor((8, 64), T.float32)):
        with T.Kernel(1):
            if T.sme.lanes() != 16:
                T.evaluate(T.ret(-1))
            pg = T.sme.predicate(32, group=4)
            one = T.sme.dup(1.0, dtype)
            values = T.sme.join(one, one, one, one)
            T.sme.zero()
            for _ in T.serial(iterations):
                step(values, one)
            for g in T.serial(8):
                T.sme.store(Y[g, 0], pg, T.sme.read_group(g), 4)

    return tilelang.compile(main, target="sme2")


def stream_kernel(rows):
    """Read each element once with four independent grouped ZA sums."""

    def update(x, i, pg, one):
        for g in range(4):
            vectors = T.sme.load(x[i, g, 0], pg, 4)
            T.sme.mla(g, vectors, one, lane=g)

    @T.prim_func
    def main(X: T.Tensor((rows, 4, 64), T.float32), Y: T.Tensor((4, 64), T.float32)):
        with T.Kernel(1):
            if T.sme.lanes() != 16:
                T.evaluate(T.ret(-1))
            pg = T.sme.predicate(32, group=4)
            one = T.sme.dup(1.0)
            T.sme.zero()
            for i in T.serial(rows):
                update(X, i, pg, one)
            for g in T.serial(4):
                T.sme.store(Y[g, 0], pg, T.sme.read_group(g), 4)

    return tilelang.compile(main, target="sme2")


def trial(name, fn, work, unit="gflops"):
    for _ in range(3):
        fn()
    samples = []
    for _ in range(9):
        start = perf_counter_ns()
        fn()
        samples.append(perf_counter_ns() - start)
    rate = work / statistics.median(samples)
    print(name, f"{rate:.2f}", flush=True)
    return {"work": work, "median_" + unit: rate, "best_" + unit: work / min(samples), "samples_ns": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    require_sme()
    torch.manual_seed(7)
    results = {}
    for dtype in ("float16", "bfloat16", "float32"):
        iters = 262144
        kernel = register_kernel(dtype, iters)
        y = torch.empty(8, 64)
        expected = iters * 4 * (1 if dtype == "float32" else 2)
        name = "sme_" + dtype
        results[name] = trial(name, lambda kernel=kernel, y=y: kernel(y), 2 * y.numel() * expected)
        torch.testing.assert_close(y, torch.full_like(y, expected), rtol=0, atol=0)
    for dtype in (torch.bfloat16, torch.float32):
        name = "mm_" + str(dtype).split(".")[-1]
        sweep = {}
        for m, k, n in [(2048, 2048, 2048), (1, 2048, 8192), (35, 2048, 8192), (128, 2048, 8192), (256, 1024, 1024), (512, 512, 512)]:
            x = torch.randn(m, k, dtype=dtype)
            w = torch.randn(n, k, dtype=dtype)
            z = torch.empty(m, n, dtype=dtype)
            shape = f"{m}x{k}x{n}"
            sweep[shape] = trial(name + " " + shape, lambda x=x, w=w, z=z: torch.mm(x, w.T, out=z), 2 * m * k * n)
            torch.testing.assert_close(z[:2, :2].float(), x[:2].float() @ w[:2].T.float(), atol=0.6, rtol=0.03)
        best = max(sweep, key=lambda s: sweep[s]["best_gflops"])
        results[name] = dict(**sweep[best], shape=best, sweep=sweep)
    rows = 524288
    kernel = stream_kernel(rows)
    x = torch.ones(rows, 4, 64)
    y = torch.empty(4, 64)
    results["sme_read"] = trial("sme_read", lambda: kernel(x, y), x.nbytes, "gb_s")
    torch.testing.assert_close(y, torch.full_like(y, rows), atol=0, rtol=0)
    results["torch_read"] = trial("torch_read", lambda: x.sum(), x.nbytes, "gb_s")
    assert x.sum().item() == x.numel()
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
