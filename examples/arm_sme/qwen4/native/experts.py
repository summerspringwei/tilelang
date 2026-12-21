"""Fused single-token expert jobs. Each worker owns the complete MLP of its routes."""

from functools import lru_cache

import torch
import tilelang
from tilelang.arm_sme import language as T

from ..fused.vectors import s, op, read, mul, rounded, silu


def pack_widening(codes):
    """Experimental FMLAL panels. Alternate output halves for even/odd ZA groups."""
    e, n, k = codes.shape
    if codes.dtype != torch.int8 or n % 128 or k % 128:
        raise ValueError("Expected complete FP8 panels")
    return codes.view(e, n // 128, 2, 2, 2, 16, k).permute(0, 1, 6, 3, 5, 2, 4).contiguous().view(e, n // 128, k, 128)


def expand(pair, ph):
    def half(raw, part):
        x = op(f"svshll{part}_n_s16", raw, 7)
        return op("svreinterpret_f16_s16", op("svand_n_s16_x", ph, x, -16385))

    return s.join(*(half(s.get(pair, i, group=2), part) for i in range(2) for part in ("b", "t")))


@lru_cache(None)
def grouped_experts(experts, top, h, d, workers, lookahead=16, *, widen=False, depth=4, stream=0):
    """One launch for all selected experts, including both projections and SwiGLU."""
    if (
        min(experts, top, h, d, workers) < 1
        or stream < 0
        or (stream and widen)
        or h % 128
        or d % 128
        or workers > top
        or depth not in (1, 2, 4)
        or not 0 <= lookahead < min(h, d)
        or lookahead % 8
    ):
        raise ValueError("Invalid routed GEMV schedule")
    width = 128 if widen else 64
    groups = width // 64
    pair = 1 if widen else 2
    steps = 8 // pair

    def projection(x, w, scales, e, j, k, ph, pc, pg, zeros):
        s.zero()
        with T.serial(k // 128) as block:
            if stream:
                s.zero(0x55)
                ahead = T.min((j * k // 128 + block) + stream, w.shape[1] * k // 128 - 1)
                with T.serial(64) as line:
                    s.prefetch(w[e, ahead // (k // 128), ahead % (k // 128) * 64 + line, 0], pg)
            else:
                for g in range(groups):
                    s.write_group(g, zeros)
            with T.serial(16) as r:
                p = block * 16 + r
                a = op("svreinterpret_f16_u16", op("svld1rq_u16", ph, T.access_ptr(x[8 * p], "r")))
                if lookahead and not stream:
                    ahead = T.min(p * steps + lookahead // pair, k // pair - steps)
                    for off in range(0, steps, 2):
                        s.prefetch(w[e, j, ahead + off, 0], pg)
                for l in range(0, steps, depth):
                    raw = [s.load(w[e, j, p * steps + l + i, 0], pc, 2, streaming=bool(stream)) for i in range(depth)]
                    for i in range(depth):
                        v = expand(raw[i], ph)
                        if widen:
                            s.mla(0, v, a, lane=l + i, dtype="float16")
                        else:
                            s.dot(0, v, a, lane=l + i, dtype="float16")
            scale = s.dup(scales[e, j // (128 // width), block] * 256.0)
            for g in range(groups):
                s.mla(groups + g, s.read_group(g), scale, lane=0)
        return [s.read_group(groups + g) for g in range(groups)]

    def narrow(x, y):
        return op("svreinterpret_u16_f16", op("svcvt_f16_f32_x2", s.join(x, y), version=2))

    def activate(gate, up, mid, j, pg, ph):
        for g in range(groups):
            values = []
            for i in range(4):
                a = rounded(s.get(gate[g], i), pg)
                b = rounded(s.get(up[g], i), pg)
                values.append(rounded(mul(rounded(silu(a, pg), pg), b, pg), pg))
            for t in range(2):
                s.store(mid[j * width + 64 * g + 32 * t], ph, narrow(values[2 * t], values[2 * t + 1]))

    def job(x, mid, gu, sg, down, sd, y, i, e, ph, pc, pg, pp, zeros):
        with T.serial(d // width) as j:
            gate = projection(x, gu, sg, e, j, h, ph, pc, pg, zeros)
            up = projection(x, gu, sg, e, j + d // width, h, ph, pc, pg, zeros)
            activate(gate, up, mid, j, pg, ph)
        with T.serial(h // width) as j:
            data = projection(mid, down, sd, e, j, d, ph, pc, pg, zeros)
            for g in range(groups):
                s.store(y[i, j * width + g * 64], pp, data[g], 4)

    @T.prim_func
    def main(
        X: T.Tensor((1, h), T.uint16),
        GU: T.Tensor((experts, 2 * d // width, h // pair, 128), T.int8),
        SG: T.Tensor((experts, 2 * d // 128, h // 128), T.float32),
        Down: T.Tensor((experts, h // width, d // pair, 128), T.int8),
        SD: T.Tensor((experts, h // 128, d // 128), T.float32),
        IDs: T.Tensor((top,), T.int32),
        Y: T.Tensor((top, h), T.float32),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            x = T.alloc_local((h,), T.uint16)
            mid = T.alloc_local((d,), T.uint16)
            ph = s.predicate(16)
            pc = s.predicate(8, group=2)
            pg = s.predicate()
            pp = s.predicate(32, group=4)
            zero = s.dup(0.0)
            zeros = s.join(zero, zero, zero, zero)
            for j in T.serial(h // 32):
                s.store(x[32 * j], ph, narrow(read(X[0, 32 * j], pg), read(X[0, 32 * j + 16], pg)))
            for i in T.serial(top * task // workers, top * (task + 1) // workers):
                e = IDs[i]
                if e < 0 or e >= experts:
                    T.evaluate(T.ret(-2))
                job(x, mid, GU, SG, Down, SD, Y, i, e, ph, pc, pg, pp, zeros)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")


@lru_cache(None)
def route_one(experts, top):
    """Select by BF16 order and reverse expert ID. Preserve ties and score rounding."""
    if experts % 16 or not 1 <= top <= experts <= 65535:
        raise ValueError("Expected full 16-lane router panels")

    def largest(rank, pg):
        best = s.load(rank[0], pg)
        for i in range(1, experts // 16):
            best = op("svmax_s32_x", pg, best, s.load(rank[16 * i], pg))
        return op("svmaxv_s32", pg, best, result="int32")

    @T.prim_func
    def main(
        X: T.Tensor((1, experts), T.uint16),
        Scores: T.Tensor((1, top), T.bfloat16),
        IDs: T.Tensor((top,), T.int32),
        Back: T.Tensor((1, top), T.int32),
    ):
        with T.Kernel(1):
            pg = s.predicate()
            rank = T.alloc_local((experts,), T.int32)
            weights = T.alloc_local((top,), T.float32)
            total = T.alloc_local((1,), T.float32)
            for e in T.serial(experts):
                bits = T.cast(X[0, e], "int32")
                key = T.if_then_else(bits >= 32768, 32768 - bits, bits)
                rank[e] = key * 65536 + (65535 - e)
            for i in T.serial(top):
                v = largest(rank, pg)
                idx = 65535 - (v & 65535)
                IDs[i] = idx
                Back[0, i] = i
                rank[idx] = -2147483647
                weights[i] = T.reinterpret(T.cast(X[0, idx], "uint32") << 16, "float32")
            total[0] = 0.0
            peak = weights[0]
            for i in T.serial(top):
                weights[i] = T.exp(weights[i] - peak)
                total[0] += weights[i]
            for i in T.serial(top):
                Scores[0, i] = T.cast(weights[i] / total[0], "bfloat16")

    return tilelang.compile(main, target="sme2")
