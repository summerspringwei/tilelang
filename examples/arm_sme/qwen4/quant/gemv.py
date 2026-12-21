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


def expand_pair(raw, offset, group):
    # M4 supports two-vector byte LUTI4. Two lookups feed one VGx4 SDOT.
    lo = s.lookup(s.get(raw, offset, group), 0, dtype="int8", group=2)
    hi = s.lookup(s.get(raw, offset + 1, group), 0, dtype="int8", group=2)
    return s.join(s.get(lo, 0, 2), s.get(lo, 1, 2), s.get(hi, 0, 2), s.get(hi, 1, 2))


def project(q, factors, w, scales, e, j, k, block, bits, pg, pipeline, *, lookahead):
    blocks = k // block

    def accumulate(b, group):
        acc = s.read_group(group, dtype="int32")
        f = s.join(*(op("svcvt_f32_s32_x", pg, s.get(acc, i)) for i in range(4)))
        sc = s.load(scales[e, j, b, 0], s.predicate(32, group=4), 4)
        scaled = s.join(*(scale(s.get(sc, i), factors[b], pg) for i in range(4)))
        s.mla(1, f, scaled, pairwise=True)

    def activation(p):
        return op("svld1rq_s8", s.predicate(8), T.access_ptr(q[p * 16], "r"))

    s.zero()
    if pipeline and bits == 4 and block == 128 and blocks % 2 == 0:
        pc = s.predicate(8, group=4)
        with T.serial(blocks // 2) as batch:
            # At SVL=512 the even VGx4 groups occupy ZA.D tiles 0,2,4,6.
            # Reset two independent INT32 sums while preserving FP32 group 1.
            s.zero(0x55)
            with T.serial(2) as slot:
                b = batch * 2 + slot
                # Prefetch 4 KiB blocks across adjacent panels. Clamp the
                # flat block index before splitting it so hints cannot reach
                # a different expert, even at the final panel of a short K.
                ahead = T.min(j * blocks + b + lookahead, w.shape[1] * blocks - 1)
                with T.serial(32) as line:
                    s.prefetch(w[e, ahead // blocks, (ahead % blocks) * 32 + line, 0], pg)
                with T.serial(8) as t:
                    p = b * 8 + t
                    # Issue both 256-byte loads before their dependent lookups.
                    packed = [s.load(w[e, j, p * 4 + i, 0], pc, 4, streaming=True) for i in (0, 2)]
                    a = activation(p)
                    for lane in range(4):
                        v = expand_pair(packed[lane // 2], 2 * (lane % 2), 4)
                        s.dot(slot * 2, v, a, lane=lane)
            # Preserve the original FP32 FMA order across quantization blocks.
            for slot in range(2):
                accumulate(batch * 2 + slot, slot * 2)
    else:
        # Reference schedule also handles Q8 and arbitrary legal block counts.
        pc = s.predicate(8, group=bits // 2)
        zero = s.dup(0, "int32")
        zeros = s.join(zero, zero, zero, zero)
        with T.serial(blocks) as b:
            s.write_group(0, zeros, dtype="int32")
            with T.serial(block // 16) as t:
                p = b * (block // 16) + t
                a = activation(p)
                for lane in range(4):
                    raw = s.load(w[e, j, 4 * p + lane, 0], pc, bits // 2)
                    v = expand_pair(raw, 0, 2) if bits == 4 else raw
                    s.dot(0, v, a, lane=lane)
            accumulate(b, 0)
    return s.read_group(1)


@lru_cache(None)
def dense(n, k, workers=2, block=128, bits=4, *, pipeline=True):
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
            py = s.predicate(16, group=2)
            s.load_zt(LUT[0])
            quantize(X, q, factors, k, block, pg)
            for j in T.serial(task * (n // 64 // workers), (task + 1) * (n // 64 // workers)):
                v = project(q, factors, W, Scales, 0, j, k, block, bits, pg, pipeline, lookahead=16)
                store_bf16(Y, 0, 64 * j, py, s.get(v, 0), s.get(v, 1), s.get(v, 2), s.get(v, 3))

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")


@lru_cache(None)
def experts(e, top, h, d, workers=2, block=128, bits=4, *, pipeline=True):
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

    # At the Qwen4 expert shape, use the last gate/up panel to warm the
    # down projection and the last four down panels to warm the next route.
    # Other shapes retain the bounded per-projection pipeline alone.
    prime_next = pipeline and bits == 4 and block == 128 and h == 2048 and d == 512
    lookahead = 12

    def prime(w, idx, panel, k, pg):
        # Each packed row is 128 bytes. The 48 KiB prefix fits in each of
        # gate, up and down separately at this shape.
        with T.serial(lookahead * 32) as line:
            s.prefetch(w[idx, panel + line // (k // 4), line % (k // 4), 0], pg)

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
            py = s.predicate(32, group=4)
            s.load_zt(LUT[0])
            quantize(X, x, sx, h, block, pg)
            for i in T.serial(task * top // workers, (task + 1) * top // workers):
                idx = IDs[i]
                if idx < 0 or idx >= e:
                    T.evaluate(T.ret(-2))
                for j in T.serial(d // 64):
                    if prime_next:  # noqa: SIM102 - specialize before building the runtime guard
                        if j == d // 64 - 1:
                            prime(Down, idx, 0, d, pg)
                    gate = project(x, sx, GU, SG, idx, j, h, block, bits, pg, pipeline, lookahead=lookahead)
                    up = project(x, sx, GU, SG, idx, j + d // 64, h, block, bits, pg, pipeline, lookahead=lookahead)
                    activate(gate, up, mid, j, pg)
                quantize(mid, z, sz, d, block, pg)
                for j in T.serial(h // 64):
                    if prime_next:  # noqa: SIM102 - specialize before building the runtime guard
                        if j == h // 64 - 4 and i + 1 < (task + 1) * top // workers:
                            nxt = IDs[i + 1]
                            if nxt < 0 or nxt >= e:
                                T.evaluate(T.ret(-2))
                            prime(GU, nxt, 0, h, pg)
                            prime(GU, nxt, d // 64, h, pg)
                    out = project(z, sz, Down, SD, idx, j, d, block, bits, pg, pipeline, lookahead=lookahead)
                    s.store(Y[i, j * 64], py, out, 4)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")
