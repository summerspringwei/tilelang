"""TileLang Metal read bandwidth control for the SME2 stream benchmark."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

import tilelang
from tilelang import language as T


def metal_stream(n, depth=64, lanes=1, threads=256):
    """Each thread reduces one column. Adjacent threads read contiguous data."""
    if min(n, depth, threads) <= 0 or lanes not in (1, 2, 4) or n % (depth * lanes * threads):
        raise ValueError("Use a positive, whole number of threadgroups and 1, 2 or 4 lanes")
    blocks = n // (depth * lanes * threads)

    @T.prim_func
    def main(X: T.Tensor((depth, blocks * threads, lanes), T.float32), Y: T.Tensor((blocks * threads, lanes), T.float32)):
        with T.Kernel(blocks, threads=threads) as bx:
            acc = T.alloc_local((lanes,), T.float32)
            t = bx * threads + T.get_thread_binding()
            for v in T.vectorized(lanes):
                acc[v] = 0.0
            for i in T.serial(depth):
                for v in T.vectorized(lanes):
                    acc[v] += X[i, t, v]
            for v in T.vectorized(lanes):
                Y[t, v] = acc[v]

    return tilelang.compile(main, target="metal", execution_backend="torch")


def measure(host, x, depth, lanes, threads, batch, warmup, repeats):
    fn = metal_stream(x.numel(), depth, lanes, threads)
    src = x.view(depth, -1, lanes)
    dst = torch.empty_like(src[0])
    fn(src, dst)
    torch.mps.synchronize()

    def time_batch():
        start = perf_counter_ns()
        for _ in range(batch):
            fn(src, dst)
        torch.mps.synchronize()
        return perf_counter_ns() - start

    until = perf_counter_ns() + int(warmup * 1e9)
    while perf_counter_ns() < until:
        time_batch()
    ns = [time_batch() for _ in range(repeats)]
    if not torch.equal(dst.cpu(), host.view(depth, -1, lanes).sum(0)):
        raise RuntimeError("Incorrect Metal checksum")
    work = x.nbytes * batch
    row = dict(
        depth=depth,
        lanes=lanes,
        threads=threads,
        batch=batch,
        input_bytes=x.nbytes,
        bytes=work,
        median_gbs=work / median(ns),
        best_gbs=work / min(ns),
        samples_ns=ns,
    )
    print(f"depth {depth:4} x{lanes}  {threads:3} threads  median {row['median_gbs']:7.2f}  best {row['best_gbs']:7.2f} GB/s", flush=True)
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=int, default=768)
    parser.add_argument("--depth", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--lanes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--threads", type=int, nargs="+", default=[256])
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--warmup", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.mib, args.batch, args.repeats) < 1 or args.warmup < 0:
        parser.error("Use positive sizes, counts and a nonnegative warm-up")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        parser.error("Requires Apple Metal and PyTorch with torch.mps.compile_shader")
    torch.manual_seed(35)
    torch.set_num_threads(4)
    host = torch.randint(-3, 4, (args.mib * 262144,), dtype=torch.float32)
    x = host.to("mps")
    results = [
        measure(host, x, d, l, t, args.batch, args.warmup, args.repeats) for d in args.depth for l in args.lanes for t in args.threads
    ]
    args.out.write_text(json.dumps(dict(warmup_s=args.warmup, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
