"""Top-k routing, expert scheduling and fused sparse/shared output."""

from functools import lru_cache

from ..native.capture import current, launch
import tilelang
import torch
from tilelang.arm_sme import language as T
from .pointwise import swiglu, project, words
from .vectors import add, op, read, store, rounded, s, scale


@lru_cache(None)
def route(experts, top, padded):
    """Top-k normalized softmax and counting sort. Equal scores choose the lower id."""
    m = T.dynamic("m")
    slots = T.dynamic("slots")

    @T.prim_func
    def main(
        X: T.Tensor((m, experts), T.bfloat16),
        Scores: T.Tensor((m, top), T.bfloat16),
        IDs: T.Tensor((slots,), T.int32),
        Gather: T.Tensor((slots,), T.int32),
        Back: T.Tensor((m, top), T.int32),
        Size: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1):
            values = T.alloc_local((experts,), T.float32)
            ids = T.alloc_local((top,), T.int32)
            weights = T.alloc_local((top,), T.float32)
            counts = T.alloc_local((experts,), T.int32)
            position = T.alloc_local((experts,), T.int32)
            idx = T.alloc_local((1,), T.int32)
            best = T.alloc_local((1,), T.float32)
            for e in T.serial(experts):
                counts[e] = 0
            for i in T.serial(m):
                for e in T.serial(experts):
                    values[e] = T.cast(X[i, e], "float32")
                for r in T.serial(top):
                    best[0] = -1e30
                    idx[0] = 0
                    for e in T.serial(experts):
                        if values[e] > best[0]:
                            best[0] = values[e]
                            idx[0] = e
                    ids[r] = idx[0]
                    weights[r] = best[0]
                    values[idx[0]] = -1e30
                peak = weights[0]
                best[0] = 0.0
                for r in T.serial(top):
                    weights[r] = T.exp(weights[r] - peak)
                    best[0] += weights[r]
                for r in T.serial(top):
                    Scores[i, r] = T.cast(weights[r] / best[0], "bfloat16")
                    if padded:
                        Back[i, r] = ids[r]
                        counts[ids[r]] += 1
                    else:
                        Back[i, r] = i * top + r
                        Gather[i * top + r] = i
                        IDs[i * top + r] = ids[r]
            if padded:
                idx[0] = 0
                for e in T.serial(experts):
                    position[e] = idx[0] * 16
                    for _j in T.serial((counts[e] + 15) // 16):
                        IDs[idx[0]] = e
                        idx[0] += 1
                Size[0] = idx[0]
                for p in T.serial(idx[0] * 16):
                    Gather[p] = 0
                for i, r in T.grid(m, top):
                    e = Back[i, r]
                    Gather[position[e]] = i
                    Back[i, r] = position[e]
                    position[e] += 1
            else:
                Size[0] = m * top

    return tilelang.compile(main, target="sme2")


@lru_cache(None)
def gather(width, compact):
    m = T.dynamic("m")
    rows = T.dynamic("rows")

    @T.prim_func
    def main(X: T.Tensor((m, width), T.uint16), Ids: T.Tensor((rows,), T.int32), Y: T.Tensor((rows, width), T.uint16)):
        with T.Kernel(1):
            pg = s.predicate()
            ph = s.predicate(16)
            for i in T.serial(rows):
                r = Ids[i]
                if r < 0 or r >= m:
                    T.evaluate(T.ret(-2))
                for j in T.serial(width // 32):
                    if compact:
                        a = read(X[r, j * 32], pg)
                        b = read(X[r, j * 32 + 16], pg)
                        v = op("svcvt_f16_f32_x2", s.join(a, b), version=2)
                        s.store(Y[i, j * 32], ph, op("svreinterpret_u16_f16", v))
                    else:
                        s.store(Y[i, j * 32], ph, s.load(X[r, j * 32], ph))

    return tilelang.compile(main, target="sme2")


@lru_cache(None)
def reduce_experts(width, top, compact):
    m = T.dynamic("m")
    rows = T.dynamic("rows")
    dtype = T.float32 if compact else T.uint16

    def combine(x, y, back, weights, shared, i, j, g, pg):
        result = s.dup(0.0)
        for r in range(top):
            a = x[back[i, r], j]
            v = rounded(s.load(a, pg), pg) if compact else read(a, pg)
            prod = scale(v, T.cast(weights[i, r], "float32"), pg)
            result = add(result, rounded(prod, pg), pg)
        other = rounded(scale(read(shared[i, j], pg), g, pg), pg)
        store(y[i, j], add(rounded(result, pg), other, pg), pg)

    @T.prim_func
    def main(
        X: T.Tensor((rows, width), dtype),
        Back: T.Tensor((m, top), T.int32),
        Weights: T.Tensor((m, top), T.bfloat16),
        Shared: T.Tensor((m, width), T.uint16),
        Gate: T.Tensor((m, 1), T.bfloat16),
        Y: T.Tensor((m, width), T.uint16),
    ):
        with T.Kernel(1):
            pg = s.predicate()
            for i in T.serial(m):
                g = T.cast(T.cast(1.0 / (1.0 + T.exp(-T.cast(Gate[i, 0], "float32"))), "bfloat16"), "float32")
                for j in T.serial(width // 16):
                    combine(X, Y, Back, Weights, Shared, i, 16 * j, g, pg)

    return tilelang.compile(main, target="sme2")


def mlp(layer, x):
    m, h = x.shape
    experts = layer.experts
    top = layer.gate.top_k
    compact = experts.gate_up.compact
    padded = m >= 8
    logits = project(layer.gate, x)
    e = logits.shape[-1]
    capacity = min(m * top * 16, m * top + 15 * e) if padded else m * top
    ids = torch.empty(capacity, dtype=torch.int32)
    select = torch.empty_like(ids)
    inverse = torch.empty((m, top), dtype=torch.int32)
    weights = torch.empty((m, top), dtype=torch.bfloat16)
    plan = current.get()
    grouped = plan is not None and compact and plan.schedule is not None
    if grouped and plan.schedule.vector_route and e % 16 == 0:
        from ..native.experts import route_one

        launch("route_one", route_one(e, top), words(logits), weights, ids, inverse)
    else:
        count = torch.empty(1, dtype=torch.int32)
        launch("route", route(e, top, padded), logits, weights, ids, select, inverse, count)
        blocks = int(count[0]) if padded else m * top
        rows = blocks * (16 if padded else 1)
        ids = ids[:blocks]
    if grouped:
        from ..native.experts import grouped_experts

        gu, down = experts.gate_up, experts.down
        config = plan.schedule
        workers = min(config.workers, top)
        routed = torch.empty(top, h, dtype=torch.float32)
        kernel = grouped_experts(e, top, h, down.k, workers, config.lookahead, depth=config.depth)
        launch("mlp.experts.grouped", kernel, words(x), gu.weight, gu.scales, down.weight, down.scales, ids, routed, workers)
    else:
        a = torch.empty((rows, h), dtype=torch.float16 if compact else torch.bfloat16)
        launch("gather", gather(h, compact), words(x), select[:rows], a.view(torch.uint16))
        hidden = swiglu(experts.gate_up(a, ids, padded), inverse if padded else None)
        routed = experts.down(hidden, ids, padded)
    shared = layer.shared_expert
    values = project(shared.down_proj, swiglu(project(shared.gate_up, x)))
    activation = project(layer.shared_expert_gate, x)
    y = torch.empty_like(x)
    launch(
        "reduce_experts",
        reduce_experts(h, top, compact),
        routed if compact else words(routed),
        inverse,
        weights,
        words(values),
        activation,
        words(y),
    )
    return y
