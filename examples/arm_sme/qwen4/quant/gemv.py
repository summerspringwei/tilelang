"""ZT0 lookup and signed INT8 dot products for cached-token projections."""

from functools import lru_cache

import tilelang
from tilelang.arm_sme import language as T
from ..fused.vectors import s, op, read, rounded, mul, silu, scale, store
from ..mopa import store_bf16


def quantize(src, q, factors, k, block, pg):
    # The reciprocal multiply and round-to-nearest-even define the A8
    # rounding rule, including values right on a half-integer boundary.
    with T.serial(k // block) as b:
        peak = op("svabs_f32_x", pg, read(src[b * block], pg))
        for t in range(1, block // 16):
            peak = op("svmax_f32_x", pg, peak, op("svabs_f32_x", pg, read(src[b * block + t * 16], pg)))
        a = op("svmaxv_f32", pg, peak, result="float32")
        step = T.max(a, 1e-20) / 127.0
        s.store(factors[b], s.predicate(count=1), s.dup(step))
        with T.serial(block // 16) as t:
            i = b * block + t * 16
            v = scale(read(src[i], pg), 1.0 / step, pg)
            z = op("svcvt_s32_f32_x", pg, op("svrintn_f32_x", pg, v))
            op("svst1b_s32", pg, T.access_ptr(q[i], "w"), z, result="void")


def project(q, factors, w, scales, e, j, k, block, bits, pg, pc, zeros):
    # ZA group 0 holds signed dot products for the current K block.
    # Group 1 accumulates scaled blocks in FP32 across the projection.
    s.zero()
    with T.serial(k // block) as b:
        s.write_group(0, zeros, dtype="int32")
        with T.serial(block // 16) as t:
            p = b * (block // 16) + t
            a = op("svld1rq_s8", s.predicate(8), T.access_ptr(q[p * 16], "r"))
            for lane in range(4):
                if bits == 4:
                    # LUTI4 x2 expands each 64-byte half into 128 signed
                    # weights. SDOT consumes both halves without a spill.
                    raw = s.load(w[e, j, 4 * p + lane, 0], pc, 2)
                    lo = s.lookup(s.get(raw, 0, 2), 0, dtype="int8", group=2)
                    hi = s.lookup(s.get(raw, 1, 2), 0, dtype="int8", group=2)
                    v = s.join(s.get(lo, 0, 2), s.get(lo, 1, 2), s.get(hi, 0, 2), s.get(hi, 1, 2))
                else:
                    v = s.load(w[e, j, 4 * p + lane, 0], pc, 4)
                s.dot(0, v, a, lane=lane)
        acc = s.read_group(0, dtype="int32")
        f = s.join(*(op("svcvt_f32_s32_x", pg, s.get(acc, i)) for i in range(4)))
        sc = s.load(scales[e, j, b, 0], s.predicate(32, group=4), 4)
        scaled = s.join(*(scale(s.get(sc, i), factors[b], pg) for i in range(4)))
        s.mla(1, f, scaled, pairwise=True)
    return s.read_group(1)


@lru_cache(None)
def dense(n, k, workers=2, block=128, bits=4):
    if min(n, k, workers, block) < 1 or block % 16 or k % block or n % (64 * workers) or bits not in (4, 8):
        raise ValueError("Incomplete quantized GEMV panels")
    wt = T.uint8 if bits == 4 else T.int8

    @T.prim_func
    def main(
        X: T.Tensor((k,), T.uint16),
        W: T.Tensor((1, n // 64, k // 4, 32 * bits), wt),
        Scales: T.Tensor((1, n // 64, k // block, 64), T.float32),
        LUT: T.Tensor((64,), T.int8),
        Y: T.Tensor((1, n), T.bfloat16),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            q = T.alloc_local((k,), T.int8)
            factors = T.alloc_local((k // block,), T.float32)
            pg = s.predicate()
            pc = s.predicate(8, group=bits // 2)
            py = s.predicate(16, group=2)
            zero = s.dup(0, "int32")
            zeros = s.join(zero, zero, zero, zero)
            s.load_zt(LUT[0])
            quantize(X, q, factors, k, block, pg)
            for j in T.serial(task * (n // 64 // workers), (task + 1) * (n // 64 // workers)):
                v = project(q, factors, W, Scales, 0, j, k, block, bits, pg, pc, zeros)
                store_bf16(Y, 0, 64 * j, py, s.get(v, 0), s.get(v, 1), s.get(v, 2), s.get(v, 3))

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")


@lru_cache(None)
def experts(e, top, h, d, workers=2, block=128, bits=4):
    if (
        min(e, top, h, d, workers, block) < 1
        or block % 16
        or h % block
        or d % block
        or d % 64
        or h % 64
        or bits not in (4, 8)
        or not workers <= top <= e
    ):
        raise ValueError("Incompatible grouped expert geometry")
    wt = T.uint8 if bits == 4 else T.int8

    def activate(gate, up, mid, j, pg):
        for lane in range(4):
            a = rounded(s.get(gate, lane), pg)
            b = rounded(s.get(up, lane), pg)
            v = mul(rounded(silu(a, pg), pg), b, pg)
            store(mid[j * 64 + lane * 16], v, pg)

    @T.prim_func
    def main(
        X: T.Tensor((h,), T.uint16),
        GU: T.Tensor((e, 2 * d // 64, h // 4, 32 * bits), wt),
        SG: T.Tensor((e, 2 * d // 64, h // block, 64), T.float32),
        Down: T.Tensor((e, h // 64, d // 4, 32 * bits), wt),
        SD: T.Tensor((e, h // 64, d // block, 64), T.float32),
        IDs: T.Tensor((top,), T.int32),
        Y: T.Tensor((top, h), T.float32),
        LUT: T.Tensor((64,), T.int8),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            x = T.alloc_local((h,), T.int8)
            sx = T.alloc_local((h // block,), T.float32)
            mid = T.alloc_local((d,), T.uint16)
            z = T.alloc_local((d,), T.int8)
            sz = T.alloc_local((d // block,), T.float32)
            pg = s.predicate()
            pc = s.predicate(8, group=bits // 2)
            py = s.predicate(32, group=4)
            zero = s.dup(0, "int32")
            zeros = s.join(zero, zero, zero, zero)
            s.load_zt(LUT[0])
            quantize(X, x, sx, h, block, pg)
            for i in T.serial(task * top // workers, (task + 1) * top // workers):
                idx = IDs[i]
                if idx < 0 or idx >= e:
                    T.evaluate(T.ret(-2))
                for j in T.serial(d // 64):
                    gate = project(x, sx, GU, SG, idx, j, h, block, bits, pg, pc, zeros)
                    up = project(x, sx, GU, SG, idx, j + d // 64, h, block, bits, pg, pc, zeros)
                    activate(gate, up, mid, j, pg)
                quantize(mid, z, sz, d, block, pg)
                for j in T.serial(h // 64):
                    out = project(z, sz, Down, SD, idx, j, d, block, bits, pg, pc, zeros)
                    s.store(Y[i, j * 64], py, out, 4)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")
