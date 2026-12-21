"""Token and sharded n-gram embedding lookup and PLE gating."""

from functools import lru_cache

from ..native.capture import current, launch

import tilelang
import torch
from tilelang.arm_sme import language as T
from .pointwise import words, normalize, project
from .vectors import s, add, read, rounded, mul, total, store, scale
from .linear import conv


@lru_cache(None)
def embed(vocab, groups, h):
    m = T.dynamic("m")

    @T.prim_func
    def main(IDs: T.Tensor((m,), T.int64), W: T.Tensor((vocab, h), T.uint16), Y: T.Tensor((m, groups, h), T.uint16)):
        with T.Kernel(1):
            pc = s.predicate(16, group=2)
            for i in T.serial(m):
                row = IDs[i]
                if row < 0 or row >= vocab:
                    T.evaluate(T.ret(-1))
                for j in T.serial(h // 64):
                    v = s.load(W[row, 64 * j], pc, 2)
                    for g in T.serial(groups):
                        s.store(Y[i, g, j * 64], pc, v, 2)

    return tilelang.compile(main, target="sme2")


@lru_cache(None)
def hashes(heads, eos):
    """Mix the current token with one or two prior tokens, resetting at EOS."""
    m = T.dynamic("m")

    @T.prim_func
    def main(
        X: T.Tensor((m,), T.int64),
        History: T.Tensor((2,), T.int64),
        Mult: T.Tensor((3,), T.int64),
        Sizes: T.Tensor((heads * 2,), T.int64),
        Offsets: T.Tensor((heads * 2,), T.int64),
        Y: T.Tensor((m, heads * 2), T.int64),
    ):
        with T.Kernel(1):
            for i in T.serial(m):
                a = (X[i] * Mult[0]) ^ (History[0] * Mult[1])
                b = a ^ (History[1] * Mult[2])
                for j in T.serial(heads):
                    Y[i, j] = a % Sizes[j] + Offsets[j]
                    Y[i, j + heads] = b % Sizes[j + heads] + Offsets[j + heads]
                History[1] = T.if_then_else(X[i] == eos, T.int64(eos), History[0])
                History[0] = X[i]

    return tilelang.compile(main, target="sme2")


@lru_cache(None)
def lookup(rows, width):
    count = T.dynamic("count")

    @T.prim_func
    def main(
        IDs: T.Tensor((count,), T.int64),
        Shard: T.Tensor((rows, width), T.uint8),
        LUT: T.Tensor((256,), T.uint16),
        Y: T.Tensor((count, width), T.uint16),
        owner: T.int32,
    ):
        with T.Kernel(1):
            for i in T.serial(count):
                row = IDs[i] - T.cast(owner, "int64") * rows
                if row >= 0 and row < rows:
                    for j in T.serial(width):
                        Y[i, j] = LUT[T.cast(Shard[row, j], "int32")]

    return tilelang.compile(main, target="sme2")


def ngrams(module, ids, state):
    table = module.ngram_embedding
    heads = module.heads_per_ngram
    if "history" not in state:
        state["history"] = torch.full((2,), module.eos_token_id, dtype=torch.int64)
    index = torch.empty(len(ids), 2 * heads, dtype=torch.int64)
    launch(
        "hashes",
        hashes(heads, module.eos_token_id),
        ids,
        state["history"],
        module.layer_multipliers,
        module.ngram_heads_vocab_sizes,
        module.ngram_heads_offsets,
        index,
    )
    y = torch.empty(index.numel(), table.width, dtype=torch.bfloat16)
    # Only open the requested table shards. No pointer table crosses the ABI.
    f = lookup(table.rows, table.width)
    if (plan := current.get()) is not None:
        plan.lookup(f, index, table, y)
        return y.view(len(ids), -1)
    for shard in sorted({i // table.rows for i in index.flatten().tolist()}):
        if not 0 <= shard < len(table.shards):
            raise IndexError("Invalid n-gram hash")
        f(index.flatten(), table.shards[shard], table.lut, words(y), shard)
    return y.view(len(ids), -1)


@lru_cache(None)
def gate(groups, h):
    m = T.dynamic("m")

    @T.prim_func
    def main(
        K: T.Tensor((m, groups, h), T.uint16),
        Q: T.Tensor((m, groups, h), T.uint16),
        V: T.Tensor((m, h), T.uint16),
        Y: T.Tensor((m, groups, h), T.uint16),
    ):
        with T.Kernel(1):
            pg = s.predicate()
            score = T.alloc_local((1,), T.float32)
            for t, g in T.grid(m, groups):
                score[0] = 0.0
                for j in T.serial(h // 16):
                    a = read(K[t, g, 16 * j], pg)
                    b = read(Q[t, g, 16 * j], pg)
                    score[0] += total(rounded(mul(a, b, pg), pg), pg)
                z = T.cast(T.cast(score[0], "bfloat16"), "float32") * (h**-0.5)
                root = T.sqrt(T.max(T.max(z, -z), 1e-6))
                signed = T.if_then_else(z > 0.0, root, T.if_then_else(z < 0.0, -root, 0.0))
                weight = T.cast(T.cast(1.0 / (1.0 + T.exp(-signed)), "bfloat16"), "float32")
                for j in T.serial(h // 16):
                    store(Y[t, g, j * 16], scale(read(V[t, 16 * j], pg), weight, pg), pg)

    return tilelang.compile(main, target="sme2")


@lru_cache(None)
def lexical_residual(width):
    m = T.dynamic("m")

    @T.prim_func
    def main(
        X: T.Tensor((m, width), T.uint16),
        Y: T.Tensor((m, width), T.uint16),
        Conv: T.Tensor((m, width), T.uint16),
        Out: T.Tensor((m, width), T.uint16),
    ):
        with T.Kernel(1):
            pg = s.predicate()
            for i, j in T.grid(m, width // 16):
                v = rounded(add(read(Y[i, j * 16], pg), read(Conv[i, j * 16], pg), pg), pg)
                store(Out[i, j * 16], add(read(X[i, j * 16], pg), v, pg), pg)

    return tilelang.compile(main, target="sme2")


def ple(layer, x, ids, state, offset):
    group, h = layer.hc_count, layer.hidden_size
    features = ngrams(layer.ple_embedding, ids, state)
    key = normalize(project(layer.key_proj, features), layer.norm_key)
    query = normalize(x, layer.norm_query)
    value = project(layer.value_proj, features)
    y = torch.empty_like(x)
    launch(
        "gate", gate(group, h), words(key).view(-1, group, h), words(query).view(-1, group, h), words(value), words(y).view(-1, group, h)
    )
    extra = conv(normalize(y, layer.norm_conv), layer.taps, state, offset, layer.conv1d.dilation[0])
    out = torch.empty_like(x)
    launch("lexical_residual", lexical_residual(group * h), words(x), words(y), words(extra), words(out))
    return out
