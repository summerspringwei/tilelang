"""SME2 projections for Qwen4. All buffers live on the CPU."""

from functools import lru_cache

import torch
import tilelang
from tilelang.arm_sme import language as T


def pack_fp8(w):
    """[E,N,K] E4M3FN -> contiguous blocks, then K pairs across each output row."""
    e, n, k = w.shape
    if n % 128 or k % 128 or w.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected E4M3FN weights with complete 128x128 blocks")
    return (
        w.view(torch.int8)
        .view(e, n // 128, 128, k // 128, 64, 2)
        .permute(0, 1, 3, 4, 2, 5)
        .contiguous()
        .view(e, n // 128, k // 128, 64, 4, 64)
    )


def _fp16_pair(raw, ph):
    # A finite E4M3FN value divided by 256 has the same exponent field
    # in binary16. Sign extension copies bit 7 into the new sign bit.
    # Clear the old sign at bit 14. Subnormals obey the same identity.
    def widen(which):
        v = T.sme.acle(f"svunpk{which}_s16", raw)
        v = T.sme.acle("svlsl_n_s16_x", ph, v, 7)
        v = T.sme.acle("svand_n_s16_x", ph, v, -16385)
        return T.sme.acle("svreinterpret_f16_s16", v)

    return widen("lo"), widen("hi")


def fp8_matvec(experts, n, k, routes, shared, rows=1):
    """Gather only top-k experts, expanding codes in registers for SME2 FDOT."""
    tokens = T.dynamic("tokens")
    nb, kb = n // 128, k // 128

    def update(w, x, expert, i, j, q, p, pb, ph):
        acts = []
        for row in range(rows):
            bits = T.sme.acle("svld1rq_u16", ph, T.access_ptr(x[q * rows + row, j * 128 + 8 * p], "r"))
            acts.append(T.sme.acle("svreinterpret_f16_u16", bits))
        for lane in range(4):
            for group in range(2):
                a = T.sme.load(w[expert, i, j, 4 * p + lane, group * 2, 0], pb)
                b = T.sme.load(w[expert, i, j, 4 * p + lane, group * 2 + 1, 0], pb)
                values = T.sme.join(*_fp16_pair(a, ph), *_fp16_pair(b, ph))
                for row, act in enumerate(acts):
                    T.sme.dot(2 * row + group, values, act, lane=lane, dtype="float16")

    def accumulate(out, slot, i, scale, pg, pc):
        for group in range(2 * rows):
            pos = i * 128 + 64 * (group % 2)
            dest = slot * rows + group // 2
            sums = T.sme.read_group(group)
            old = T.sme.load(out[dest, pos], pc, 4)
            vals = [T.sme.acle("svmla_n_f32_x", pg, T.sme.get(old, r), T.sme.get(sums, r), scale) for r in range(4)]
            T.sme.store(out[dest, pos], pc, T.sme.join(*vals), 4)

    @T.prim_func
    def main(
        X: T.Tensor((tokens * rows * (1 if shared else routes), k), T.uint16),
        W: T.Tensor((experts, nb, kb, 64, 4, 64), T.int8),
        S: T.Tensor((experts, nb, kb), T.float32),
        IDs: T.Tensor((tokens, routes), T.int32),
        Y: T.Tensor((tokens * routes * rows, n), T.float32),
    ):
        with T.Kernel(1):
            if T.sme.lanes() != 16:
                T.evaluate(T.ret(-1))
            pb = T.sme.predicate(8)
            ph = T.sme.predicate(16)
            pg = T.sme.predicate()
            pc = T.sme.predicate(32, group=4)
            for t, r in T.grid(tokens, routes):
                expert = IDs[t, r]
                if expert < 0 or expert >= experts:
                    T.evaluate(T.ret(-2))
                for i in T.serial(nb):
                    T.sme.zero()
                    for g in T.serial(2 * rows):
                        T.sme.store(Y[(t * routes + r) * rows + g // 2, 128 * i + 64 * (g % 2)], pc, T.sme.read_group(g), 4)
                    for j in T.serial(kb):
                        T.sme.zero()
                        for p in T.serial(16):
                            update(W, X, expert, i, j, t if shared else t * routes + r, p, pb, ph)
                        accumulate(Y, t * routes + r, i, S[expert, i, j] * 256.0, pg, pc)

    return main


def pack_bf16(w, groups=4):
    """Interleave K pairs within 64-channel groups for indexed BF16 dot."""
    e, n, k = w.shape
    if w.dtype != torch.bfloat16 or n % (64 * groups) or k % 8:
        raise ValueError("Expected aligned BF16 panels")
    return (
        w.view(e, n // (64 * groups), groups, 64, k // 2, 2)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
        .view(e, n // (64 * groups), k // 2, groups, 128)
    )


def bf16_matvec(experts, n, k, routes, shared, groups=4):
    """Project one or more rows, accumulating four output panels in parallel."""
    tokens = T.dynamic("tokens")
    width = 64 * groups

    def update(w, x, expert, q, i, j, pg, px):
        act = T.sme.acle("svld1rq_bf16", px, T.access_ptr(x[q, 8 * j], "r"))
        for lane in range(4):
            for b in range(groups):
                weight = T.sme.load(w[expert, i, 4 * j + lane, b, 0], pg, 4)
                T.sme.dot(b, weight, act, lane=lane, dtype="bfloat16")

    @T.prim_func
    def main(
        X: T.Tensor((tokens * (1 if shared else routes), k), T.bfloat16),
        W: T.Tensor((experts, n // width, k // 2, groups, 128), T.bfloat16),
        IDs: T.Tensor((tokens, routes), T.int32),
        Y: T.Tensor((tokens * routes, n), T.float32),
    ):
        with T.Kernel(1):
            if T.sme.lanes() != 16:
                T.evaluate(T.ret(-1))
            pg = T.sme.predicate(16, group=4)
            px = T.sme.predicate(16)
            py = T.sme.predicate(32, group=4)
            for t, r in T.grid(tokens, routes):
                idx = IDs[t, r]
                if idx < 0 or idx >= experts:
                    T.evaluate(T.ret(-2))
                for i in T.serial(n // width):
                    T.sme.zero()
                    for j in T.serial(k // 8):
                        update(W, X, idx, t if shared else t * routes + r, i, j, pg, px)
                    for b in T.serial(groups):
                        T.sme.store(Y[t * routes + r, i * width + 64 * b], py, T.sme.read_group(b), 4)

    return main


@lru_cache
def projection(experts, n, k, routes, shared, compressed, rows=1):
    if min(experts, n, k, routes) < 1 or k % 128 or n % (128 if compressed else 256):
        raise ValueError("Unsupported projection shape")
    if rows not in (1, 2, 4) or (rows != 1 and not compressed):
        raise ValueError("Only compact FP8 panels can share multiple activation rows")
    program = fp8_matvec(experts, n, k, routes, shared, rows) if compressed else bf16_matvec(experts, n, k, routes, shared)
    return tilelang.compile(program, target="sme2")


def require_sme():
    """Check the host and the actual SVL before starting a large load."""
    import subprocess

    if subprocess.check_output(["sysctl", "-n", "hw.optional.arm.FEAT_SME2"], text=True).strip() != "1":
        raise RuntimeError("Requires an SME2 host")

    @T.prim_func
    def main(N: T.Tensor((1,), T.int32)):
        with T.Kernel(1):
            N[0] = T.cast(T.sme.lanes(), "int32")

    n = torch.empty(1, dtype=torch.int32)
    tilelang.compile(main, target="sme2")(n)
    if n.item() != 16:
        raise RuntimeError("The Qwen4 kernels require 512-bit streaming vectors")


@lru_cache
def gated_delta(heads, dim, copies, workers=0, ahead=0):
    """In-place single-token FP32 gated delta rule for grouped value heads."""
    if dim % 64 != 0 or heads % copies != 0 or not 0 <= ahead < heads:
        raise ValueError("Gated delta requires complete value panels and head groups")
    s = T.sme

    def panel(q, key, value, decay, beta, state, out, h, col, pg, pc, time=0):
        index = time * heads + h
        # Accumulate the key projection of the previous state in one ZA group.
        s.zero()
        with T.serial(dim // 4) as i:
            ks = s.acle("svld1rq_f32", pg, T.access_ptr(key[index // copies, 4 * i], "r"))
            # The first pass consumes 64-column panels. Fetch the same
            # columns of the next head while its predecessor is live.
            if ahead:
                for r in range(4):
                    for t in (0, 32):
                        s.prefetch(state[T.min(h + ahead, heads - 1), 4 * i + r, col + t], pg)
            for r in range(4):
                row = s.load(state[h, 4 * i + r, col], pc, 4)
                s.mla(0, row, ks, lane=r)
        memory = s.read_group(0)
        target = s.load(value[index, col], pc, 4)
        d = s.dup(decay[index])
        b = s.dup(beta[index])
        delta = []
        for i in range(4):
            diff = s.acle("svmls_f32_x", pg, s.get(target, i), s.get(memory, i), d)
            delta.append(s.acle("svmul_f32_x", pg, diff, b))

        # Fuse the rank-one update and query projection. Reuse each updated
        # state vector immediately, before the next row is touched.
        s.zero()
        with T.serial(dim // 4) as i:
            ks = s.acle("svld1rq_f32", pg, T.access_ptr(key[index // copies, 4 * i], "r"))
            qs = s.acle("svld1rq_f32", pg, T.access_ptr(q[index // copies, 4 * i], "r"))
            for r in range(4):
                old = s.load(state[h, 4 * i + r, col], pc, 4)
                scaled = [s.acle("svmul_f32_x", pg, s.get(old, j), d) for j in range(4)]
                new = s.join(*[s.acle("svmla_lane_f32", scaled[j], delta[j], ks, r) for j in range(4)])
                s.store(state[h, 4 * i + r, col], pc, new, 4)
                s.mla(0, new, qs, lane=r)
        if workers:
            s.store(out[time, h, col], pc, s.read_group(0), 4)
        else:
            s.store(out[h, col], pc, s.read_group(0), 4)

    if workers:
        if workers < 1 or heads % workers:
            raise ValueError("Head count must divide evenly across workers")
        tokens = T.dynamic("tokens")

        @T.prim_func
        def sequence(
            Q: T.Tensor((tokens * (heads // copies), dim), T.float32),
            K: T.Tensor((tokens * (heads // copies), dim), T.float32),
            V: T.Tensor((tokens * heads, dim), T.float32),
            Decay: T.Tensor((tokens * heads,), T.float32),
            Beta: T.Tensor((tokens * heads,), T.float32),
            State: T.Tensor((heads, dim, dim), T.float32),
            Y: T.Tensor((tokens, heads, dim), T.float32),
            task: T.int32,
        ):
            with T.Kernel(1):
                if s.lanes() != 16 or task < 0 or task >= workers:
                    T.evaluate(T.ret(-1))
                pg = s.predicate()
                pc = s.predicate(32, group=4)
                for a, j, t in T.grid(heads // workers, dim // 64, tokens):
                    panel(Q, K, V, Decay, Beta, State, Y, a + task * (heads // workers), 64 * j, pg, pc, t)

        return tilelang.compile(sequence.with_attr("tl.sme_parallel", "task"), target="sme2")

    @T.prim_func
    def main(
        Q: T.Tensor((heads // copies, dim), T.float32),
        K: T.Tensor((heads // copies, dim), T.float32),
        V: T.Tensor((heads, dim), T.float32),
        Decay: T.Tensor((heads,), T.float32),
        Beta: T.Tensor((heads,), T.float32),
        State: T.Tensor((heads, dim, dim), T.float32),
        Y: T.Tensor((heads, dim), T.float32),
    ):
        with T.Kernel(1):
            if T.sme.lanes() != 16:
                T.evaluate(T.ret(-1))
            pg = T.sme.predicate()
            pc = T.sme.predicate(32, group=4)
            for h, j in T.grid(heads, dim // 64):
                panel(Q, K, V, Decay, Beta, State, Y, h, 64 * j, pg, pc)

    return tilelang.compile(main, target="sme2")
