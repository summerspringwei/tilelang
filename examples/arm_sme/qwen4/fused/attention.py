"""Causal grouped-query attention with per-worker score scratch and compressed indexing."""

from functools import lru_cache

from ..native.capture import current, launch

import tilelang
import torch
from tilelang.arm_sme import language as T

from .pointwise import normalize, project, words
from .vectors import s, op, read, store, rounded, add, mul, group_sum, exponential, total, sigmoid


@lru_cache(None)
def angles(half):
    m = T.dynamic("m")

    @T.prim_func
    def main(F: T.Tensor((half,), T.float32), Out: T.Tensor((m, 2, half), T.bfloat16), offset: T.int32):
        with T.Kernel(1):
            for i, j in T.grid(m, half):
                theta = F[j] * T.cast(offset + i, "float32")
                Out[i, 0, j] = T.cast(T.cos(theta), "bfloat16")
                Out[i, 1, j] = T.cast(T.sin(theta), "bfloat16")

    return tilelang.compile(main, target="sme2")


@lru_cache(None)
def rotate(heads, d, half):
    m = T.dynamic("m")

    @T.prim_func
    def main(X: T.Tensor((m, heads, d), T.uint16), CS: T.Tensor((m, 2, half), T.uint16)):
        with T.Kernel(1):
            pg = s.predicate()
            for i, h, j in T.grid(m, heads, half // 16):
                a = read(X[i, h, 16 * j], pg)
                b = read(X[i, h, half + 16 * j], pg)
                c = read(CS[i, 0, 16 * j], pg)
                v = read(CS[i, 1, 16 * j], pg)
                left = op("svsub_f32_x", pg, rounded(mul(a, c, pg), pg), rounded(mul(b, v, pg), pg))
                right = add(rounded(mul(b, c, pg), pg), rounded(mul(a, v, pg), pg), pg)
                store(X[i, h, 16 * j], left, pg)
                store(X[i, h, half + 16 * j], right, pg)

    return tilelang.compile(main, target="sme2")


def rope(x, cs):
    _, h, d = x.shape
    half = cs.shape[-1]
    if half % 16 or half * 2 > d:
        raise ValueError("Invalid rotary width")
    launch("rotate", rotate(h, d, half), words(x), words(cs))
    return x


def inner(q, k, t, h, pos, kv, d, pc, pg):
    s.zero()
    for j in range(d // 128):
        a = s.load(q[t, h, 128 * j], pc, 4)
        b = s.load(k[pos, kv, 128 * j], pc, 4)
        s.dot(0, a, b, dtype="bfloat16", pairwise=True)
    return group_sum(s.read_group(0), pg)


@lru_cache(None)
def attention(heads, kv, d, workers, sparse):
    """Compute one causal row at a time without repeating KV heads or writing a score matrix."""
    if d % 128 or heads % kv or heads % workers:
        raise ValueError("Invalid attention shape")
    m, n, size, padding = T.dynamic("m"), T.dynamic("n"), T.dynamic("size"), T.dynamic("padding")

    def visible(count, bound):
        if sparse:  # noqa: SIM102
            return T.min(bound - sparse + 1, count // sparse * sparse) + count % sparse
        return count

    def index(ids, i, j):
        return ids[i, j] if sparse else j

    def update(v, pos, h, w, pg):
        for g in range(d // 64):
            a = s.join(*(read(v[pos, h, 64 * g + 16 * l], pg) for l in range(4)))
            s.mla(g, a, s.dup(w), lane=0)

    def flush(y, gate, i, h, pg):
        for g in range(d // 64):
            part = s.read_group(g)
            for l in range(4):
                j = 64 * g + 16 * l
                z = rounded(sigmoid(read(gate[i, h, j], pg), pg), pg)
                store(y[i, h, j], mul(rounded(s.get(part, l), pg), z, pg), pg)

    @T.prim_func
    def main(
        Q: T.Tensor((m, heads, d), T.bfloat16),
        K: T.Tensor((n, kv, d), T.bfloat16),
        V: T.Tensor((n, kv, d), T.uint16),
        Gate: T.Tensor((m, heads, d), T.uint16),
        IDs: T.Tensor((m, size), T.int32),
        Scores: T.Tensor((workers, padding), T.float32),
        Y: T.Tensor((m, heads, d), T.uint16),
        task: T.int32,
    ):
        with T.Kernel(1):
            if s.lanes() != 16 or task < 0 or task >= workers or n < m or padding < ((T.min(size, n) if sparse else n) + 15) // 16 * 16:
                T.evaluate(T.ret(-1))
            peak = T.alloc_local((1,), T.float32)
            mass = T.alloc_local((1,), T.float32)
            pg = s.predicate()
            pc = s.predicate(16, group=4)
            for t, hh in T.grid(m, heads // workers):
                h = task * (heads // workers) + hh
                kh = h // (heads // kv)
                length = visible(n - m + t + 1, size)
                peak[0] = -1e30
                for p in T.serial(length):
                    pos = index(IDs, t, p)
                    if sparse:  # noqa: SIM102
                        if pos < 0 or pos > n - m + t:
                            T.evaluate(T.ret(-2))
                    dot = inner(Q, K, t, h, pos, kh, d, pc, pg)
                    score = T.cast(T.cast(T.cast(T.cast(dot, "bfloat16"), "float32") * (d**-0.5), "bfloat16"), "float32")
                    Scores[task, p] = score
                    peak[0] = T.max(peak[0], score)
                for p in T.serial(length, (length + 15) // 16 * 16):
                    Scores[task, p] = -1e30
                mass[0] = 0.0
                for p in T.serial((length + 15) // 16):
                    a = s.load(Scores[task, p * 16], pg)
                    b = exponential(op("svsub_n_f32_x", pg, a, peak[0]), pg)
                    mass[0] += total(b, pg)
                    s.store(Scores[task, p * 16], pg, b)
                inv = 1.0 / mass[0]
                s.zero()
                for p in T.serial(length):
                    w = T.cast(T.cast(Scores[task, p] * inv, "bfloat16"), "float32")
                    update(V, index(IDs, t, p), kh, w, pg)
                flush(Y, Gate, t, h, pg)

    return tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")


@lru_cache(None)
def pool(ratio, d):
    groups = T.dynamic("groups")

    def mean(x, y, t, j, pg):
        result = read(x[t, 0, j], pg)
        for i in range(1, ratio):
            result = add(result, read(x[t, i, j], pg), pg)
        store(y[t, 0, j], op("svmul_n_f32_x", pg, result, 1.0 / ratio), pg)

    @T.prim_func
    def main(X: T.Tensor((groups, ratio, d), T.uint16), Y: T.Tensor((groups, 1, d), T.uint16)):
        with T.Kernel(1):
            pg = s.predicate()
            for t, j in T.grid(groups, d // 16):
                mean(X, Y, t, j * 16, pg)

    return tilelang.compile(main, target="sme2")


@lru_cache(None)
def select(heads, d, ratio, budget):
    """Select complete groups by summed positive logits. Always keep the causal tail."""
    m, groups = T.dynamic("m"), T.dynamic("groups")
    keep = budget // ratio

    @T.prim_func
    def main(
        Q: T.Tensor((m, heads, d), T.bfloat16),
        K: T.Tensor((groups, 1, d), T.bfloat16),
        Scores: T.Tensor((groups,), T.float32),
        IDs: T.Tensor((m, keep * ratio + ratio - 1), T.int32),
        offset: T.int32,
    ):
        with T.Kernel(1):
            pg = s.predicate()
            pc = s.predicate(16, group=4)
            best = T.alloc_local((1,), T.float32)
            winner = T.alloc_local((1,), T.int32)
            for t in T.serial(m):
                count = t + offset + 1
                complete = count // ratio
                if complete <= keep:
                    for i in T.serial(count):
                        IDs[t, i] = i
                else:
                    for g in T.serial(complete):
                        Scores[g] = 0.0
                        for h in T.serial(heads):
                            dot = inner(Q, K, t, h, g, 0, d, pc, pg)
                            Scores[g] += T.max(dot, 0.0)
                    for r in T.serial(keep):
                        best[0] = -1.0
                        winner[0] = 0
                        for g in T.serial(complete):
                            if Scores[g] > best[0]:
                                best[0] = Scores[g]
                                winner[0] = g
                        for j in T.serial(ratio):
                            IDs[t, r * ratio + j] = winner[0] * ratio + j
                        Scores[winner[0]] = -1.0
                    for j in T.serial(count % ratio):
                        IDs[t, keep * ratio + j] = complete * ratio + j

    return tilelang.compile(main, target="sme2")


def append(state, name, x):
    if name in state:
        x = torch.cat((state[name], x))
    state[name] = x
    return x


def indices(layer, x, cs, cache, offset):
    h, d = layer.index_n_heads, layer.index_head_dim
    ratio = layer.compress_ratio
    budget = layer.token_budget // ratio * ratio
    m = len(x)
    q, k = project(layer.index_qk_proj, x).view(m, h + 1, d).split([h, 1], 1)
    # Keep the raw keys so a request may grow beyond the selection budget.
    raw = append(cache, "index", k.contiguous())
    freqs = append(cache, "angles", cs)
    groups = len(raw) // ratio
    if groups <= budget // ratio:
        return torch.empty(m, 1, dtype=torch.int32), 0
    pooled = torch.empty(groups, 1, d, dtype=torch.bfloat16)
    pool(ratio, d)(words(raw[: groups * ratio]).view(groups, ratio, d), words(pooled))
    keys = rope(normalize(pooled, layer.k_layernorm), freqs[: groups * ratio : ratio])
    queries = rope(normalize(q, layer.q_layernorm), cs)
    ids = torch.empty(m, budget + ratio - 1, dtype=torch.int32)
    select(h, d, ratio, budget)(queries, keys, torch.empty(groups), ids, offset)
    return ids, ratio


def full_attention(layer, x, cs, cache, offset):
    m, d = len(x), layer.head_dim
    plan = current.get()
    pair = project(layer.q_proj, x).view(m, -1, d * 2)
    q, gate = pair.chunk(2, -1) if plan is None else plan.split(pair)
    q = rope(normalize(q, layer.q_norm), cs)
    k = rope(normalize(project(layer.k_proj, x).view(m, -1, d), layer.k_norm), cs)
    v = project(layer.v_proj, x).view(m, -1, d)
    if plan is None:
        k = append(cache, "k", k)
        v = append(cache, "v", v)
        ids, ratio = indices(layer.indexer, x, cs, cache, offset)
    else:
        # The engine checks the complete request against the selection budget.
        k = plan.append(cache, "k", k)
        v = plan.append(cache, "v", v)
        ids, ratio = torch.empty(1, 1, dtype=torch.int32), 0
    n = ids.shape[-1] if ratio else len(k)
    workers = 4 if m >= 8 and q.shape[1] % 4 == 0 else 1
    scores = torch.empty(workers, (n + 15) // 16 * 16)
    y = torch.empty_like(q)
    launch("attention", attention(q.shape[1], k.shape[1], d, workers, ratio), q, k, words(v), words(gate), ids, scores, words(y), workers)
    return project(layer.o_proj, y.view(m, -1))
