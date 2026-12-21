"""Small-batch decode on the same packed panels as the one-row schedules."""

from functools import lru_cache

import tilelang
from tilelang.arm_sme import language as T

from ..mopa import s, store_bf16
from ..quant.gemv import expand_pair, quantize
from ..fused.vectors import op, scale


@lru_cache(None)
def bf16(batch, n, k, workers, *, outer=True, distance=0):
    if distance < 0 or not 1 <= batch <= 8 or min(n, k, workers) < 1 or n % (64 * workers) or k % (32 if outer else 8):
        raise ValueError("Invalid BF16 panel geometry")

    def update(x, pairs, w, j, p, ph, pc):
        if not outer:
            acts = [op("svld1rq_bf16", ph, T.access_ptr(x[r, 8 * p], "r")) for r in range(batch)]
        if distance:
            ahead = T.min(j * (k // 8) + p + distance, n // 64 * (k // 8) - 1)
            for i in range(4):
                for off in (0, 64):
                    s.prefetch(w[ahead // (k // 8), 4 * (ahead % (k // 8)) + i, off], ph)
        for i in range(4):
            b = s.load(w[j, 4 * p + i, 0], pc, 4, streaming=bool(distance))
            if outer:
                a = op("svreinterpret_bf16_s32", s.load(pairs[4 * p + i, 0], s.predicate(32, count=batch)))
                for t in range(4):
                    s.mopa(t, ph, ph, a, s.get(b, t), dtype="bfloat16")
            else:
                for r in range(batch):
                    s.dot(r, b, acts[r], lane=i, dtype="bfloat16")

    def flush(y, j, py):
        if outer:
            for start in range(0, batch, 4):
                tiles = [s.read(g, start) for g in range(4)]
                for r in range(min(4, batch - start)):
                    store_bf16(y, start + r, 64 * j, py, *(s.get(tile, r) for tile in tiles))
        else:
            for r in range(batch):
                tile = s.read_group(r)
                store_bf16(y, r, 64 * j, py, *(s.get(tile, t) for t in range(4)))

    @T.prim_func
    def main(
        X: T.Tensor((batch, k), T.bfloat16),
        W: T.Tensor((n // 64, k // 2, 128), T.bfloat16),
        Y: T.Tensor((batch, n), T.bfloat16),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            ph = s.predicate(16)
            pc = s.predicate(16, group=4)
            py = s.predicate(16, group=2)
            pairs = T.alloc_local((k // 2, batch), T.int32)
            if outer:
                pg = s.predicate()
                live = s.predicate(32, count=batch)
                for p in T.serial(k // 32):
                    for r in T.serial(batch):
                        a = s.load(X[r, p * 32], ph)
                        s.write_slice(0, r, pg, op("svreinterpret_s32_bf16", a), dtype="int32")
                    for t in T.serial(16):
                        s.store_slice(0, t, live, pairs[p * 16 + t, 0], vertical=True)
            for j in T.serial(task * (n // 64 // workers), (task + 1) * (n // 64 // workers)):
                s.zero()
                for p in T.serial(k // 8):
                    update(X, pairs, W, j, p, ph, pc)
                flush(Y, j, py)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")


def q4_project(q, factors, w, scales, e, j, k, rows, pg, distance):
    # Interleaved ZA groups hold one INT32 block and one FP32 sum per row.
    blocks = k // 128
    batch = len(rows)
    pc = s.predicate(8, group=4)

    def update(q, w, j, p, pc):
        acts = [op("svld1rq_s8", s.predicate(8), T.access_ptr(q[r * k + p * 16], "r")) for r in rows]
        raw = [s.load(w[e, j, p * 4 + i, 0], pc, 4, streaming=True) for i in (0, 2)]
        for i in range(4):
            v = expand_pair(raw[i // 2], 2 * (i % 2), 4)
            for r in range(batch):
                s.dot(2 * r, v, acts[r], lane=i)

    def accumulate(factors, scales, j, b, pg):
        sc = s.load(scales[e, j, b, 0], s.predicate(32, group=4), 4)
        for r in range(batch):
            acc = s.read_group(2 * r, dtype="int32")
            f = s.join(*(op("svcvt_f32_s32_x", pg, s.get(acc, i)) for i in range(4)))
            scaled = s.join(*(scale(s.get(sc, i), factors[rows[r] * blocks + b], pg) for i in range(4)))
            s.mla(2 * r + 1, f, scaled, pairwise=True)

    s.zero()
    with T.serial(blocks) as b:
        s.zero(0x55)
        ahead = T.min(j * blocks + b + distance, w.shape[1] * blocks - 1)
        with T.serial(32) as line:
            s.prefetch(w[e, ahead // blocks, (ahead % blocks) * 32 + line, 0], pg)
        with T.serial(8) as t:
            update(q, w, j, b * 8 + t, pc)
        accumulate(factors, scales, j, b, pg)
    return [s.read_group(2 * r + 1) for r in range(batch)]


@lru_cache(None)
def q4(batch, n, k, workers, *, distance=16):
    if distance < 0 or not 1 <= batch <= 8 or min(n, k, workers) < 1 or n % (64 * workers) or k % 128:
        raise ValueError("Invalid Q4 panel geometry")
    blocks = k // 128

    def flush(y, j, py, values):
        for r in range(batch):
            v = values[r]
            store_bf16(y, r, 64 * j, py, *(s.get(v, i) for i in range(4)))

    @T.prim_func
    def main(
        X: T.Tensor((batch * k,), T.uint16),
        W: T.Tensor((1, n // 64, k // 4, 128), T.uint8),
        Scales: T.Tensor((1, n // 64, blocks, 64), T.float32),
        LUT: T.Tensor((64,), T.int8),
        Y: T.Tensor((batch, n), T.bfloat16),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            pg = s.predicate()
            py = s.predicate(16, group=2)
            q = T.alloc_local((batch * k,), T.int8)
            factors = T.alloc_local((batch * blocks,), T.float32)
            s.load_zt(LUT[0])
            quantize(X, q, factors, batch * k, 128, pg)
            for j in T.serial(task * (n // 64 // workers), (task + 1) * (n // 64 // workers)):
                values = q4_project(q, factors, W, Scales, 0, j, k, list(range(batch)), pg, distance)
                flush(Y, j, py, values)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")
