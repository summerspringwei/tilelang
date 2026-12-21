"""Fused normalization, activation, residual mixing and small projections."""

from functools import lru_cache

from ..native.capture import launch
import torch
import tilelang
from tilelang.arm_sme import language as T
from .vectors import s, op, read, store, group_sum, scale, add, mul, rounded, silu, sigmoid, norm


def words(x):
    if x.dtype != torch.bfloat16 or x.device.type != "cpu":
        raise ValueError("Expected CPU BF16")
    return x.contiguous().view(torch.uint16)


@lru_cache(None)
def packed_swiglu(width, compact, sparse):
    """Read both halves of the projection directly. Leave padded output rows at zero."""
    rows, active = T.dynamic("rows"), T.dynamic("active")
    dtype = T.float32 if compact else T.uint16
    if width % 16:
        raise ValueError("Expected full SwiGLU vectors")

    def block(x, z, i, j, pg):
        if compact:
            a = rounded(s.load(x[i, j], pg), pg)
            b = rounded(s.load(x[i, width + j], pg), pg)
        else:
            a = read(x[i, j], pg)
            b = read(x[i, width + j], pg)
        out = mul(rounded(silu(a, pg), pg), b, pg)
        if compact:
            v = op("svcvt_f16_f32_x", pg, rounded(out, pg))
            op("svst1h_u32", pg, T.access_ptr(z[i, j], "w"), op("svreinterpret_u32_f16", v), result="void")
        else:
            store(z[i, j], out, pg)

    @T.prim_func
    def routed(X: T.Tensor((rows, 2 * width), dtype), Back: T.Tensor((active,), T.int32), Z: T.Tensor((rows, width), T.uint16)):
        with T.Kernel(1):
            pg = s.predicate()
            for r in T.serial(active):
                i = Back[r]
                if i < 0 or i >= rows:
                    T.evaluate(T.ret(-1))
                for j in T.serial(width // 16):
                    block(X, Z, i, j * 16, pg)

    @T.prim_func
    def dense(X: T.Tensor((rows, 2 * width), dtype), Z: T.Tensor((rows, width), T.uint16)):
        with T.Kernel(1):
            pg = s.predicate()
            for i, j in T.grid(rows, width // 16):
                block(X, Z, i, j * 16, pg)

    return tilelang.compile(routed if sparse else dense, target="sme2")


def swiglu(pair, back=None):
    m, n = pair.shape
    compact = pair.dtype == torch.float32
    values = pair.contiguous() if compact else words(pair)
    indices = () if back is None else (back.flatten(),)
    allocate = torch.empty if back is None else torch.zeros
    out = allocate(m, n // 2, dtype=torch.float16 if compact else torch.bfloat16)
    launch("packed_swiglu", packed_swiglu(n // 2, compact, back is not None), values, *indices, out.view(torch.uint16))
    return out


@lru_cache(None)
def rms(width, groups, eps):
    if width % 64:
        raise ValueError("Incomplete normalization panel")
    m = T.dynamic("m")

    @T.prim_func
    def main(X: T.Tensor((m, width), T.uint16), W: T.Tensor((groups, width), T.uint16), Y: T.Tensor((m, width), T.uint16)):
        with T.Kernel(1):
            pg = s.predicate()
            for i in T.serial(m):
                ss = norm(X, i, width, pg)
                inv = 1.0 / T.sqrt(ss / width + eps)
                for j in T.serial(width // 16):
                    x = read(X[i, j * 16], pg)
                    w = op("svadd_n_f32_x", pg, read(W[i % groups, j * 16], pg), 1.0)
                    store(Y[i, j * 16], mul(scale(x, inv, pg), w, pg), pg)

    return tilelang.compile(main, target="sme2")


def normalize(x, layer):
    w = layer.weight
    n = layer.group_size or w.numel()
    out = torch.empty(x.shape, dtype=x.dtype)
    launch("rms", rms(n, w.numel() // n, layer.eps), words(x).view(-1, n), words(w).view(-1, n), words(out).view(-1, n))
    return out


@lru_cache(None)
def skinny(n, k):
    """Matvec with only one or four outputs. Avoid padding to 64 columns."""
    m = T.dynamic("m")

    @T.prim_func
    def main(X: T.Tensor((m, k), T.uint16), W: T.Tensor((n, k), T.uint16), Y: T.Tensor((m, n), T.bfloat16)):
        with T.Kernel(1):
            pg = s.predicate()
            for t, i in T.grid(m, n):
                s.zero()
                for j in T.serial(k // 64):
                    a = s.join(*(read(X[t, j * 64 + 16 * l], pg) for l in range(4)))
                    b = s.join(*(read(W[i, j * 64 + 16 * l], pg) for l in range(4)))
                    s.mla(0, a, b, pairwise=True)
                Y[t, i] = T.cast(group_sum(s.read_group(0), pg), "bfloat16")

    return tilelang.compile(main, target="sme2")


def project(layer, x):
    from ..optimized import PanelLinear

    if isinstance(layer, PanelLinear):
        return layer(x)
    n, k = layer.weight.shape
    if k % 64 or getattr(layer, "bias", None) is not None:
        raise ValueError("Unsupported projection")
    y = torch.empty((x.shape[0], n), dtype=torch.bfloat16)
    launch("skinny", skinny(n, k), words(x), words(layer.weight), y)
    return y


@lru_cache(None)
def mix_kernel(groups, width):
    m = T.dynamic("m")

    def combine(x, w, y, t, j, pg):
        value = s.dup(0.0)
        for g in range(groups):
            a = read(x[t, g, j], pg)
            gate = rounded(sigmoid(read(w[t, g, j], pg), pg), pg)
            value = add(value, rounded(mul(gate, a, pg), pg), pg)
        store(y[t, j], scale(value, 1.0 / groups, pg), pg)

    @T.prim_func
    def main(X: T.Tensor((m, groups, width), T.uint16), W: T.Tensor((m, groups, width), T.uint16), Y: T.Tensor((m, width), T.uint16)):
        with T.Kernel(1):
            pg = s.predicate()
            for i, j in T.grid(m, width // 16):
                combine(X, W, Y, i, j * 16, pg)

    return tilelang.compile(main, target="sme2")


@lru_cache(None)
def scaled_silu(width, groups):
    m = T.dynamic("m")

    @T.prim_func
    def main(X: T.Tensor((m, width), T.uint16), Y: T.Tensor((m, width), T.uint16)):
        with T.Kernel(1):
            pg = s.predicate()
            for i, j in T.grid(m, width // 16):
                store(Y[i, j * 16], silu(scale(read(X[i, j * 16], pg), 1.0 / groups, pg), pg), pg)

    return tilelang.compile(main, target="sme2")


def mix(layer, x):
    g, h = layer.hc_count, layer.hidden_size
    a = normalize(x, layer.hc_norm)
    low = project(layer.input_mix_weight_down, a)
    act = torch.empty_like(low)
    launch("scaled_silu", scaled_silu(low.shape[-1], g), words(low), words(act))
    up = project(layer.input_mix_weight_up, act)
    out = torch.empty(len(x), h, dtype=torch.bfloat16)
    launch("mix_kernel", mix_kernel(g, h), words(a).view(-1, g, h), words(up).view(-1, g, h), words(out))
    inject = project(layer.block_inject_weight, a) if layer.block_inject_weight is not None else None
    return out, inject


@lru_cache(None)
def residual(groups, width):
    m = T.dynamic("m")

    @T.prim_func
    def main(
        X: T.Tensor((m, groups, width), T.uint16),
        A: T.Tensor((m, width), T.uint16),
        G: T.Tensor((m, groups), T.bfloat16),
        Y: T.Tensor((m, groups, width), T.uint16),
    ):
        with T.Kernel(1):
            pg = s.predicate()
            for i, g in T.grid(m, groups):
                z = T.cast(G[i, g], "float32") / groups
                weight = T.cast(T.cast(2.0 / (1.0 + T.exp(-z)), "bfloat16"), "float32")
                for j in T.serial(width // 16):
                    v = rounded(scale(read(A[i, j * 16], pg), weight, pg), pg)
                    store(Y[i, g, j * 16], add(read(X[i, g, j * 16], pg), v, pg), pg)

    return tilelang.compile(main, target="sme2")


def inject(x, a, g):
    y = torch.empty_like(x)
    n, h = g.shape[-1], a.shape[-1]
    launch("residual", residual(n, h), words(x).view(-1, n, h), words(a), g, words(y).view(-1, n, h))
    return y
