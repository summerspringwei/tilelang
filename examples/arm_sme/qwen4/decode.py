"""Batch-one streaming GEMV schedules for Qwen4 on 512-bit SME2."""

from functools import lru_cache

import torch
import tilelang
from tilelang.arm_sme import language as T

from .mopa import s, store_bf16


def pack_mla(weight):
    """Interleave even and odd MLA accumulators for contiguous 128-output panels."""
    n, k = weight.shape
    if weight.dtype != torch.bfloat16 or n % 128 or k % 8:
        raise ValueError("Expected complete BF16 MLA panels")
    return weight.view(n // 128, 2, 64, k).permute(0, 3, 2, 1).contiguous().view(n // 128, k, 128)


@lru_cache(None)
def dense_mla(n, k, workers=1, lookahead=0, pipeline=True):
    if min(n, k, workers) <= 0 or n % (128 * workers) or k % 8 or lookahead < 0 or lookahead % 8 or lookahead >= k:
        raise ValueError("Invalid MLA schedule")

    def step(x, w, j, p, ph, pc, pf):
        a = s.acle("svld1rq_bf16", ph, T.access_ptr(x[0, 8 * p], "r"))
        if lookahead:
            ahead = T.min(8 * p + lookahead, k - 8)
            for offset in range(0, 8, 2):
                s.prefetch(w[j, ahead + offset, 0], pf)
        # Each widening MLA updates adjacent ZA groups with even/odd lanes.
        depth = 2 if pipeline else 1
        for start in range(0, 8, depth):
            pair = [s.load(w[j, 8 * p + start + i, 0], pc, 4) for i in range(depth)]
            for i in range(depth):
                s.mla(0, pair[i], a, lane=start + i, dtype="bfloat16")

    def flush(y, j, py):
        for g in range(2):
            tile = s.read_group(g)
            store_bf16(y, 0, j * 128 + 64 * g, py, *(s.get(tile, i) for i in range(4)))

    @T.prim_func
    def main(X: T.Tensor((1, k), T.bfloat16), W: T.Tensor((n // 128, k, 128), T.bfloat16), Y: T.Tensor((1, n), T.bfloat16), task: T.int32):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            ph = s.predicate(16)
            pc = s.predicate(16, group=4)
            py = s.predicate(16, group=2)
            pf = s.predicate()
            for j in T.serial(task * (n // 128 // workers), (task + 1) * (n // 128 // workers)):
                s.zero()
                for p in T.serial(k // 8):
                    step(X, W, j, p, ph, pc, pf)
                flush(Y, j, py)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")


@lru_cache(None)
def expert_gemv(experts, n, k, workers=1, lookahead=0, pipeline=True):
    """Accumulate individual FP8 scale blocks with DOT, then combine in ZA with MLA."""
    if min(experts, n, k, workers) <= 0 or n % 128 or k % 128 or lookahead < 0 or lookahead % 8 or lookahead >= k:
        raise ValueError("Invalid routed schedule")
    blocks = T.dynamic("blocks")

    def update(x, w, e, i, j, p, ph, pc, pf):
        a = s.acle("svreinterpret_f16_u16", s.acle("svld1rq_u16", ph, T.access_ptr(x[i, 8 * p], "r")))
        if lookahead:
            ahead = T.min(4 * p + lookahead // 2, k // 2 - 4)
            for offset in (0, 2):
                s.prefetch(w[e, j, ahead + offset, 0], pf)

        def convert(raw, half):
            bits = s.acle(f"svshll{half}_n_s16", raw, 7)
            bits = s.acle("svand_n_s16_x", ph, bits, -16385)
            return s.acle("svreinterpret_f16_s16", bits)

        depth = 4 if pipeline else 1
        for start in range(0, 4, depth):
            # Issue independent loads before the dependent widen, mask and DOT.
            codes = [s.load(w[e, j, 4 * p + start + lane, 0], pc, 2) for lane in range(depth)]
            for lane in range(depth):
                raw = [s.get(codes[lane], i, group=2) for i in range(2)]
                b = s.join(*(convert(v, half) for v in raw for half in ("b", "t")))
                s.dot(0, b, a, lane=start + lane, dtype="float16")

    @T.prim_func
    def main(
        X: T.Tensor((blocks, k), T.uint16),
        W: T.Tensor((experts, n // 64, k // 2, 128), T.int8),
        S: T.Tensor((experts, n // 128, k // 128), T.float32),
        IDs: T.Tensor((blocks,), T.int32),
        Y: T.Tensor((blocks, n), T.float32),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers:
                T.evaluate(T.ret(-1))
            ph = s.predicate(16)
            pc = s.predicate(8, group=2)
            pp = s.predicate(32, group=4)
            pf = s.predicate()
            zero = s.dup(0.0)
            zeros = s.join(zero, zero, zero, zero)
            for i in T.serial(blocks * task // workers, blocks * (task + 1) // workers):
                e = IDs[i]
                if e < 0 or e >= experts:
                    T.evaluate(T.ret(-2))
                for j in T.serial(n // 64):
                    s.zero()
                    for l in T.serial(k // 128):
                        s.write_group(0, zeros)
                        for p in T.serial(16):
                            update(X, W, e, i, j, 16 * l + p, ph, pc, pf)
                        s.mla(1, s.read_group(0), s.dup(S[e, j // 2, l] * 256.0), lane=0)
                    s.store(Y[i, 64 * j], pp, s.read_group(1), 4)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")


def short_attention(self, hidden_states, position_embeddings, attention_mask=None, cache=None, *, tl_full_history=False, **kwargs):
    """Single unpadded decode row when every cached key fits the indexer budget."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

    if not tl_full_history or cache is None or hidden_states.shape[:2] != (1, 1):
        return hf.Qwen4MoeTextAttention.forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
    # Engine verifies the bound for the whole request. Skipping the indexer
    # leaves its compression cache empty, so no mid-request switching is safe.
    q, gate = self.q_proj(hidden_states).view(1, 1, -1, 2 * self.head_dim).chunk(2, dim=-1)
    q = self.q_norm(q).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(1, 1, -1, self.head_dim)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(1, -1, 1, self.head_dim)
    q, k = hf.apply_rotary_pos_emb(q, k, *position_embeddings)
    k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
    # Fold query groups into the row dimension to reuse keys and values.
    q = q.reshape(1, k.shape[1], self.num_key_value_groups, self.head_dim)
    logits = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
    weights = logits.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(weights, v).reshape(1, 1, -1)
    return self.o_proj(out * gate.reshape(1, 1, -1).sigmoid()), weights.reshape(1, -1, 1, k.shape[-2])


def install_short_attention(model):
    from types import MethodType

    limits = []
    for block in model.model.layers:
        if hasattr(block, "self_attn"):
            attention = block.self_attn
            index = attention.indexer
            limits.append(index.token_budget // index.compress_ratio * index.compress_ratio)
            attention.forward = MethodType(short_attention, attention)
    model.tl_full_history_limit = min(limits, default=0)


@lru_cache(None)
def conv_step(channels):
    """Slide a four-token channel-major BF16 cache in place and accumulate in FP32."""
    if channels <= 0 or channels % 32:
        raise ValueError("Convolution requires complete 32-channel vectors")

    def update(cache, x, w, out, i, ph, pf):
        history = s.acle("svld4_u16", ph, T.access_ptr(cache[32 * i, 0], "r"))
        taps = [s.get(history, j) for j in (1, 2, 3)] + [s.load(x[32 * i], ph)]
        s.acle("svst4_u16", ph, T.access_ptr(cache[32 * i, 0], "w"), s.join(*taps), result="void")
        # Place each BF16 payload in the high half of an FP32 word.
        for side, part in enumerate(("lo", "hi")):
            for tap in range(4):
                words = s.acle(f"svunpk{part}_u32", taps[tap])
                a = s.acle("svreinterpret_f32_u32", s.acle("svlsl_n_u32_x", pf, words, 16))
                b = s.load(w[tap, 32 * i + 16 * side], pf)
                if tap == 0:
                    acc = s.acle("svmul_f32_x", pf, a, b)
                else:
                    acc = s.acle("svmla_f32_x", pf, acc, a, b)
            s.store(out[32 * i + 16 * side], pf, acc)

    @T.prim_func
    def main(
        Cache: T.Tensor((channels, 4), T.uint16),
        X: T.Tensor((channels,), T.uint16),
        W: T.Tensor((4, channels), T.float32),
        Y: T.Tensor((channels,), T.float32),
    ):
        with T.Kernel(1):
            if s.lanes() != 16:
                T.evaluate(T.ret(-1))
            ph = s.predicate(16)
            pf = s.predicate()
            for i in T.serial(channels // 32):
                update(Cache, X, W, Y, i, ph, pf)

    return tilelang.compile(main, target="sme2")
