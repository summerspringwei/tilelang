"""Measure useful read and copy bandwidth on a 512-bit SME2 host."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

import tilelang
from tilelang.arm_sme import language as T

s = T.sme


@lru_cache(None)
def stream(mode="read", groups=4, ahead=0):
    """Read or copy disjoint slabs. Each group transfers four 64-byte vectors."""
    if mode not in ("read", "ntread", "copy", "ntcopy", "ntboth") or groups not in (1, 2, 4, 8, 16) or ahead < 0:
        raise ValueError("Unknown transfer or invalid group count or lookahead")
    workers, rows = T.dynamic("workers"), T.dynamic("rows")
    checksum = mode in ("read", "ntread")
    out_rows = 1 if checksum else rows

    def step(x, y, task, i, pc, one):
        vectors = [s.load(x[task, i, g, 0], pc, 4, streaming=mode in ("ntread", "ntboth")) for g in range(groups)]
        for g, v in enumerate(vectors):
            if checksum:
                s.mla(g, v, one, lane=g % 4)
            else:
                s.store(y[task, i, g, 0], pc, v, 4, streaming=mode in ("ntcopy", "ntboth"))

    def body(x, y, task, pc, pg, one):
        if checksum:
            s.zero()
        if ahead:
            with T.serial(rows - ahead) as i:
                for g in range(groups):
                    s.prefetch(x[task, i + ahead, g, 0], pg)
                step(x, y, task, i, pc, one)
            with T.serial(rows - ahead, rows) as i:
                step(x, y, task, i, pc, one)
        else:
            with T.serial(rows) as i:
                step(x, y, task, i, pc, one)
        if checksum:
            for g in range(groups):
                s.store(y[task, 0, g, 0], pc, s.read_group(g), 4)

    @T.prim_func
    def main(X: T.Tensor((workers, rows, groups, 64), T.float32), Y: T.Tensor((workers, out_rows, groups, 64), T.float32), task: T.int32):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers or rows <= ahead:
                T.evaluate(T.ret(-1))
            pc = s.predicate(32, group=4)
            pg = s.predicate()
            one = s.dup(1.0)
            body(X, Y, task, pc, pg, one)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")


def measure(x, y, mode, workers, groups, ahead, warmup, repeats):
    if workers < 1 or x.numel() % (workers * groups * 64):
        raise ValueError("Each task must own a whole number of rows")
    src = x.view(workers, -1, groups, 64)
    if src.shape[1] <= ahead:
        raise ValueError("Each slab must have more rows than the prefetch distance")
    dst = y[: workers * groups * 64].view(workers, 1, groups, 64) if mode in ("read", "ntread") else y.view_as(src)
    dst.fill_(float("nan"))
    fn = stream(mode, groups, ahead)

    def run():
        fn(src, dst, workers)

    run()
    until = perf_counter_ns() + int(warmup * 1e9)
    while perf_counter_ns() < until:
        run()
    ns = []
    for _ in range(repeats):
        start = perf_counter_ns()
        run()
        ns.append(perf_counter_ns() - start)
    expected = src.sum(1, keepdim=True) if mode in ("read", "ntread") else src
    if not torch.equal(dst, expected):
        raise RuntimeError("Incorrect checksum or copy")
    work = x.nbytes * (1 if mode in ("read", "ntread") else 2)
    row = dict(
        mode=mode,
        workers=workers,
        groups=groups,
        ahead=ahead,
        input_bytes=x.nbytes,
        bytes=work,
        median_gbs=work / median(ns),
        best_gbs=work / min(ns),
        samples_ns=ns,
    )
    print(
        f"{mode:8} {workers:2} workers  x{groups:2}  ahead {ahead:3}  median {row['median_gbs']:7.2f}  best {row['best_gbs']:7.2f} GB/s",
        flush=True,
    )
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=int, default=768)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 16])
    parser.add_argument("--modes", nargs="+", default=["read", "ntread", "copy", "ntcopy", "ntboth"])
    parser.add_argument("--groups", nargs="+", type=int, default=[4])
    parser.add_argument("--ahead", nargs="+", type=int, default=[0])
    parser.add_argument("--warmup", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=51)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mib < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("Use a positive input size, nonnegative warm-up and positive sample count")
    torch.manual_seed(35)
    torch.set_num_threads(4)
    x = torch.randint(-3, 4, (args.mib * 262144,), dtype=torch.float32)
    y = torch.zeros_like(x)
    results = []
    for mode in args.modes:
        for g in args.groups:
            for a in args.ahead:
                for w in args.workers:
                    results.append(measure(x, y, mode, w, g, a, args.warmup, args.repeats))
    args.out.write_text(json.dumps(dict(warmup_s=args.warmup, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
