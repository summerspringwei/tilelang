"""Measure packed and end-to-end BF16 prompt projections on the target CPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import statistics

import torch
import tilelang
from tilelang.arm_sme import language as T

from .kernels import require_sme
from .mopa import pack_panel, panel
from .optimized import prepare


def time_call(fn, work):
    for _ in range(3):
        fn()
    samples = []
    for _ in range(9):
        start = perf_counter_ns()
        for _ in range(5):
            fn()
        samples.append((perf_counter_ns() - start) / 5)
    return {"median_gflops": work / statistics.median(samples), "best_gflops": work / min(samples), "samples_ns": samples}


def arithmetic(dtype, workers):
    """Four independent outer products per step. Check all 1024 accumulators."""
    s = T.sme
    iters = 524288
    bits = 32 if dtype == "float32" else 16

    def update(one, pg):
        for _ in range(4):
            for g in range(4):
                s.mopa(g, pg, pg, one, one, dtype=dtype)

    def drain(y, task, row, pc):
        for g in range(4):
            s.store_slice(g, row, pc, y[task, row, 16 * g])

    @T.prim_func
    def main(Y: T.Tensor((workers, 16, 64), T.float32), task: T.int32):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            pg = s.predicate(bits)
            pc = s.predicate()
            one = s.dup(1.0, dtype)
            s.zero()
            for _ in T.serial(iters // 4):
                update(one, pg)
            for row in T.serial(16):
                drain(Y, task, row, pc)

    kernel = tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")
    y = torch.empty(workers, 16, 64)
    expected = iters * (32 // bits)
    result = time_call(lambda: kernel(y, workers), 2 * y.numel() * expected)
    torch.testing.assert_close(y, torch.full_like(y, expected), rtol=0, atol=0)
    print(dtype, workers, result["median_gflops"], result["best_gflops"], flush=True)
    return result


@torch.inference_mode()
def bench(m, w, workers):
    n, k = w.shape
    x = torch.randn(m, k, dtype=torch.bfloat16)
    packed = pack_panel(w, 64)
    a = prepare(x, k)
    y = torch.empty(a.shape[0] * 16, n, dtype=torch.bfloat16)
    f = panel(n, k, workers)

    def launch():
        f(a, packed, y, workers)

    def full():
        p = prepare(x, k)
        out = torch.empty(p.shape[0] * 16, n, dtype=torch.bfloat16)
        f(p, packed, out, workers)
        return out[:m]

    launch()
    torch.testing.assert_close(y[:m], full(), atol=0, rtol=0)
    ref = x.float() @ w.float().T
    cos = torch.nn.functional.cosine_similarity(y[:m].float(), ref).min().item()
    if cos < 0.9999 or not torch.isfinite(y).all():
        raise ValueError("Incorrect matrix product")
    work = 2 * m * n * k
    result = dict(
        m=m, k=k, n=n, workers=workers, flops=work, min_cosine=cos, packed=time_call(launch, work), with_packing=time_call(full, work)
    )
    print(m, k, n, workers, round(result["packed"]["median_gflops"]), round(result["with_packing"]["median_gflops"]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(11)
    torch.set_num_threads(4)
    require_sme()
    results = []
    for n, k in [(8192, 2048), (12288, 2048), (2048, 4096), (8192, 256), (256, 8192)]:
        w = torch.randn(n, k, dtype=torch.bfloat16)
        for length in (35, 128, 256):
            for workers in (1, 4):
                results.append(bench(length, w, workers))
    peaks = {f"{dtype}_{workers}": arithmetic(dtype, workers) for dtype in ("float32", "float16", "bfloat16") for workers in (1, 4)}
    args.out.write_text(json.dumps(dict(shapes=results, arithmetic=peaks), indent=2) + "\n")


if __name__ == "__main__":
    main()
