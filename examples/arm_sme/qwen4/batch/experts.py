"""Coalesce equal expert IDs across requests, preserving per-slot output order."""

from functools import lru_cache

import tilelang
from tilelang.arm_sme import language as T

from ..fused.vectors import s, op, read, rounded, store, silu, mul
from ..native.experts import expand
from ..quant.gemv import quantize
from .panels import q4_project


def fp8_project(x, w, sc, e, j, k, rows, pg):
    ph = s.predicate(16)
    pc = s.predicate(8, group=2)
    blocks = k // 128
    s.zero()
    with T.serial(blocks) as b:
        s.zero(0x55)
        ahead = T.min(j * blocks + b + 8, w.shape[1] * blocks - 1)
        with T.serial(64) as line:
            s.prefetch(w[e, ahead // blocks, (ahead % blocks) * 64 + line, 0], pg)
        with T.serial(16) as t:
            p = 16 * b + t
            acts = [op("svreinterpret_f16_u16", op("svld1rq_u16", ph, T.access_ptr(x[r * k + 8 * p], "r"))) for r in rows]
            raw = [s.load(w[e, j, 4 * p + i, 0], pc, 2, streaming=True) for i in range(4)]
            for i in range(4):
                v = expand(raw[i], ph)
                for a in range(len(rows)):
                    s.dot(2 * a, v, acts[a], lane=i, dtype="float16")
        factor = s.dup(sc[e, j // 2, b] * 256.0)
        for a in range(len(rows)):
            s.mla(2 * a + 1, s.read_group(2 * a), factor, lane=0)
    return [s.read_group(2 * a + 1) for a in range(len(rows))]


@lru_cache(None)
def routed(batch, experts, top, h, d, workers, quant):
    if not 2 <= batch <= 8 or not 1 <= workers <= top <= experts or min(h, d) < 128 or h % 128 or d % 128:
        raise ValueError("Unsupported expert batch")
    routes = batch * top
    lanes = min(batch, 4)
    wt = T.uint8 if quant else T.int8
    at = T.int8 if quant else T.uint16
    pair = 4 if quant else 2

    def shape(n, k):
        return (experts, n // 64, k // 128, 64) if quant else (experts, n // 128, k // 128)

    def convert(src, dst, factors, k, pg):
        if quant:
            quantize(src, dst, factors, k, 128, pg)
        else:
            with T.serial(k // 32) as t:
                data = s.join(read(src[32 * t], pg), read(src[32 * t + 16], pg))
                v = op("svcvt_f16_f32_x2", data, version=2)
                s.store(dst[32 * t], s.predicate(16), op("svreinterpret_u16_f16", v))

    def project(x, factors, w, sc, e, j, k, rows, pg):
        if quant:
            return q4_project(x, factors, w, sc, e, j, k, rows, pg, 12)
        return fp8_project(x, w, sc, e, j, k, rows, pg)

    def job(x, sx, gu, sg, down, sd, y, mid, z, sz, e, slots, pg):
        rows = [i // top for i in slots]
        size = len(rows)
        with T.serial(d // 64) as j:
            gate = project(x, sx, gu, sg, e, j, h, rows, pg)
            up = project(x, sx, gu, sg, e, j + d // 64, h, rows, pg)
            for r in range(size):
                for l in range(4):
                    a = rounded(s.get(gate[r], l), pg)
                    b = rounded(s.get(up[r], l), pg)
                    store(mid[r * d + 64 * j + 16 * l], mul(rounded(silu(a, pg), pg), b, pg), pg)
        convert(mid, z, sz, size * d, pg)
        with T.serial(h // 64) as j:
            out = project(z, sz, down, sd, e, j, d, list(range(size)), pg)
            for r in range(size):
                s.store(y[slots[r], 64 * j], s.predicate(32, group=4), out[r], 4)

    def schedule(x, sx, gu, sg, down, sd, y, mid, z, sz, active, count, slots, used, offset, task, pg):
        # Both workers form the same small job list. Alternate ownership across
        # size classes so an odd job count does not bias one worker each time.
        for width in range(lanes, 0, -1):
            with T.serial(used[0]) as t:
                e = active[t]
                n = count[e]
                first = (task + workers - offset[0] % workers) % workers
                with T.serial((n // width + workers - 1 - first) // workers) as t2:
                    i = t2 * workers + first
                    ids = [slots[e, n - 1 - i * width - l] for l in range(width)]
                    job(x, sx, gu, sg, down, sd, y, mid, z, sz, e, ids, pg)
                s.store(offset[0], s.predicate(32, count=1), s.dup(offset[0] + n // width, "int32"))
                s.store(count[e], s.predicate(32, count=1), s.dup(n % width, "int32"))

    @T.prim_func
    def main(
        X: T.Tensor((batch * h,), T.uint16),
        GU: T.Tensor((experts, 2 * d // 64, h // pair, 128), wt),
        SG: T.Tensor(shape(2 * d, h), T.float32),
        Down: T.Tensor((experts, h // 64, d // pair, 128), wt),
        SD: T.Tensor(shape(h, d), T.float32),
        IDs: T.Tensor((routes,), T.int32),
        Y: T.Tensor((routes, h), T.float32),
        LUT: T.Tensor((64,), T.int8),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            x = T.alloc_local((batch * h,), at)
            sx = T.alloc_local((batch * h // 128,), T.float32)
            mid = T.alloc_local((lanes * d,), T.uint16)
            z = T.alloc_local((lanes * d,), at)
            sz = T.alloc_local((lanes * d // 128,), T.float32)
            active = T.alloc_local((routes,), T.int32)
            slots = T.alloc_local((experts, batch), T.int32)
            count = T.alloc_local((experts,), T.int32)
            used = T.alloc_local((1,), T.int32)
            offset = T.alloc_local((1,), T.int32)
            pg = s.predicate()
            if quant:
                s.load_zt(LUT[0])
            convert(X, x, sx, batch * h, pg)
            used[0] = 0
            offset[0] = 0
            for e in T.serial(experts):
                count[e] = 0
            for i in T.serial(routes):
                e = IDs[i]
                if e < 0 or e >= experts:
                    T.evaluate(T.ret(-2))
                if count[e] >= batch:
                    T.evaluate(T.ret(-2))
                if count[e] == 0:
                    active[used[0]] = e
                    used[0] += 1
                slots[e, count[e]] = i
                count[e] += 1
            schedule(x, sx, GU, SG, Down, SD, Y, mid, z, sz, active, count, slots, used, offset, task, pg)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")
