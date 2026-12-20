"""Packed four-tile Qwen4 projections on 512-bit SME2."""

from functools import lru_cache

import torch
import tilelang
from tilelang.arm_sme import language as T

s = T.sme


def pack_panel(x, width):
    """Pack adjacent BF16 pairs along K, then contiguous output channels."""
    m, k = x.shape
    if width < 1 or x.dtype != torch.bfloat16 or m % width or k % 2:
        raise ValueError("Expected complete BF16 panels")
    return x.view(m // width, width, k // 2, 2).transpose(1, 2).contiguous().view(m // width, k // 2, width * 2)


def narrow(a, b):
    return s.acle("svcvt_bf16_f32_x2", s.join(a, b), version=2)


def store_bf16(y, r, c, ph, a, b, d, e):
    s.store(y[r, c], ph, s.join(narrow(a, b), narrow(d, e)), 2)


def panel_program(n, k, workers, unroll):
    blocks = T.dynamic("blocks")

    def update(x, w, i, j, p, ph, pc):
        for step in range(unroll):
            a = s.load(x[i, unroll * p + step, 0], ph)
            b = s.load(w[j, unroll * p + step, 0], pc, 4)
            for t in range(4):
                s.mopa(t, ph, ph, a, s.get(b, t), dtype="bfloat16")

    def flush(y, i, j, t, pc):
        tiles = [s.read(g, 4 * t) for g in range(4)]
        for r in range(4):
            store_bf16(y, 16 * i + 4 * t + r, 64 * j, pc, *(s.get(tile, r) for tile in tiles))

    @T.prim_func
    def main(
        X: T.Tensor((blocks, k // 2, 32), T.bfloat16),
        W: T.Tensor((n // 64, k // 2, 128), T.bfloat16),
        Y: T.Tensor((blocks * 16, n), T.bfloat16),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            ph = s.predicate(16)
            pc = s.predicate(16, group=4)
            py = s.predicate(16, group=2)
            for offset, i in T.grid(n // (workers * 64), blocks):
                j = task * (n // (workers * 64)) + offset
                s.zero()
                for p in T.serial(k // (2 * unroll)):
                    update(X, W, i, j, p, ph, pc)
                for t in T.serial(4):
                    flush(Y, i, j, t, py)

    return main


def decode_program(n, k, workers, groups):
    def update(x, w, j, p, ph, pc):
        act = s.acle("svld1rq_bf16", ph, T.access_ptr(x[0, 8 * p], "r"))
        for lane in range(4):
            for g in range(groups):
                b = s.load(w[j + g, 4 * p + lane, 0], pc, 4)
                s.dot(g, b, act, lane=lane, dtype="bfloat16")

    def flush(y, j, py):
        for g in range(groups):
            tile = s.read_group(g)
            store_bf16(y, 0, (j + g) * 64, py, *(s.get(tile, t) for t in range(4)))

    @T.prim_func
    def main(
        X: T.Tensor((1, k), T.bfloat16), W: T.Tensor((n // 64, k // 2, 128), T.bfloat16), Y: T.Tensor((1, n), T.bfloat16), task: T.int32
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            ph = s.predicate(16)
            pc = s.predicate(16, group=4)
            py = s.predicate(16, group=2)
            for offset in T.serial(n // (workers * 64 * groups)):
                j = task * (n // (workers * 64)) + offset * groups
                s.zero()
                for p in T.serial(k // 8):
                    update(X, W, j, p, ph, pc)
                flush(Y, j, py)

    return main


@lru_cache(None)
def panel(n, k, workers=1, unroll=2, decode=False):
    if min(n, k, workers, unroll) < 1 or n % (64 * workers) or k % (2 * unroll) or k % 8:
        raise ValueError("Incomplete BF16 panels")
    groups = next(g for g in (4, 2, 1) if n % (64 * workers * g) == 0)
    f = decode_program(n, k, workers, groups) if decode else panel_program(n, k, workers, unroll)
    return tilelang.compile(f.with_attr("tl.sme_parallel", "task"), target="sme2")


def pack_experts(w):
    e, n, k = w.shape
    if n % 128 or k % 128 or w.dtype not in (torch.int8, torch.bfloat16):
        raise ValueError("Expected complete 128x128 expert panels")
    if w.dtype == torch.int8:
        # Alternate two 32-byte half-panels. SSHLLB/T now widen and shift in
        # one instruction apiece while restoring adjacent K pairs.
        return w.view(e, n // 64, 2, 2, 16, k // 2, 2).permute(0, 1, 5, 2, 4, 6, 3).contiguous().view(e, n // 64, k // 2, 128)
    return w.view(e, n // 64, 64, k // 2, 2).transpose(2, 3).contiguous().view(e, n // 64, k // 2, 128)


def routed_program(experts, n, k, compact, workers, prompt):
    def _fp16_pair(raw, ph):
        def convert(half):
            bits = s.acle(f"svshll{half}_n_s16", raw, 7)
            bits = s.acle("svand_n_s16_x", ph, bits, -16385)
            return s.acle("svreinterpret_f16_s16", bits)

        return convert("b"), convert("t")

    blocks = T.dynamic("blocks")
    rows = 16 if prompt else 1
    groups = 1 if prompt else 2
    x_type = T.uint16 if compact else T.bfloat16
    w_type = T.int8 if compact else T.bfloat16
    out_type = T.float32 if compact else T.bfloat16
    shape = (experts, n // 128, k // 128) if compact else (1,)

    def unpack(w, e, j, p, ph, pc):
        if compact:
            raw = s.load(w[e, j, p, 0], pc, 2)
            return s.join(*_fp16_pair(s.get(raw, 0, group=2), ph), *_fp16_pair(s.get(raw, 1, group=2), ph))
        return s.load(w[e, j, p, 0], pc, 4)

    def update(x, w, e, i, j, p, ph, pc):
        if prompt:
            for lane in range(2):
                a = s.load(x[i, (2 * p + lane) * 32], ph)
                if compact:
                    a = s.acle("svreinterpret_f16_u16", a)
                b = unpack(w, e, j, 2 * p + lane, ph, pc)
                for g in range(4):
                    s.mopa(g, ph, ph, a, s.get(b, g), dtype="float16" if compact else "bfloat16")
        else:
            if compact:
                act = s.acle("svreinterpret_f16_u16", s.acle("svld1rq_u16", ph, T.access_ptr(x[i, 8 * p], "r")))
            else:
                act = s.acle("svld1rq_bf16", ph, T.access_ptr(x[i, 8 * p], "r"))
            for lane in range(4):
                for g in range(groups):
                    b = unpack(w, e, j + g, 4 * p + lane, ph, pc)
                    s.dot(g, b, act, lane=lane, dtype="float16" if compact else "bfloat16")

    def drain(y, i, j, t, pp, pg, scale=None):
        def emit(row, col, v):
            if compact:
                old = s.load(y[row, col], pp, 4)
                vals = [s.acle("svmla_n_f32_x", pg, s.get(old, l), v[l], scale) for l in range(4)]
                s.store(y[row, col], pp, s.join(*vals), 4)
            else:
                store_bf16(y, row, col, pp, *v)

        if prompt:
            tiles = [s.read(g, 4 * t) for g in range(4)]
            for r in range(4):
                emit(16 * i + 4 * t + r, 64 * j, [s.get(tile, r) for tile in tiles])
        else:
            for g in range(groups):
                tile = s.read_group(g)
                emit(i, 64 * (j + g), [s.get(tile, r) for r in range(4)])

    @T.prim_func
    def main(
        X: T.Tensor((blocks, k * rows), x_type),
        W: T.Tensor((experts, n // 64, k // 2, 128), w_type),
        S: T.Tensor(shape, T.float32),
        IDs: T.Tensor((blocks,), T.int32),
        Y: T.Tensor((blocks * rows, n), out_type),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            ph = s.predicate(16)
            pc = s.predicate(8 if compact else 16, group=2 if compact else 4)
            pp = s.predicate(32 if compact else 16, group=4 if compact else 2)
            pg = s.predicate()
            for i in T.serial((blocks * task) // workers, (blocks * (task + 1)) // workers):
                e = IDs[i]
                if e < 0 or e >= experts:
                    T.evaluate(T.ret(-2))
                for offset in T.serial(n // (64 * groups)):
                    j = offset * groups
                    if compact:
                        zero = s.dup(0.0)
                        for r in T.serial(rows * groups):
                            s.store(Y[rows * i + r // groups, 64 * (j + r % groups)], pp, s.join(zero, zero, zero, zero), 4)
                        for l in T.serial(k // 128):
                            s.zero()
                            for p in T.serial(32 if prompt else 16):
                                update(X, W, e, i, j, l * (32 if prompt else 16) + p, ph, pc)
                            for t in T.serial(4 if prompt else 1):
                                drain(Y, i, j, t, pp, pg, S[e, j // 2, l] * 256.0)
                    else:
                        s.zero()
                        for p in T.serial(k // (4 if prompt else 8)):
                            update(X, W, e, i, j, p, ph, pc)
                        for t in T.serial(4 if prompt else 1):
                            drain(Y, i, j, t, pp, pg)

    return main


@lru_cache(None)
def routed_kernel(experts, n, k, compact, workers, prompt):
    if min(experts, n, k, workers) <= 0 or n % 128 or k % 128:
        raise ValueError("Invalid routed projection")
    f = routed_program(experts, n, k, compact, workers, prompt)
    return tilelang.compile(f.with_attr("tl.sme_parallel", "task"), target="sme2")


@lru_cache(None)
def transpose_pairs(k):
    """Transpose BF16 pairs as opaque words, zero-filling only the last tile."""
    if k <= 0 or k % 128:
        raise ValueError("Expected a multiple of 128 K elements")
    m = T.dynamic("m")
    blocks = T.dynamic("blocks")

    def read(x, i, j, t, pg):
        for c in range(4):
            s.load_slice(c, t, pg, x[16 * i + t, j * 64 + c * 16])

    def write(y, i, j, p, pc):
        for c in range(4):
            s.store(y[i, j * 64 + 16 * c + 4 * p, 0], pc, s.read(c, p * 4, vertical=True, dtype="int32"), 4)

    @T.prim_func
    def main(X: T.Tensor((m, k // 2), T.int32), Y: T.Tensor((blocks, k // 2, 16), T.int32)):
        with T.Kernel(1):
            if s.lanes() != 16 or blocks != (m + 15) // 16:
                T.evaluate(T.ret(-1))
            pg = s.predicate()
            pc = s.predicate(32, group=4)
            for i, j in T.grid(blocks, k // 128):
                s.zero()
                for t in T.serial(16):
                    if 16 * i + t < m:
                        read(X, i, j, t, pg)
                for p in T.serial(4):
                    write(Y, i, j, p, pc)

    return tilelang.compile(main, target="sme2")
