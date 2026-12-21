"""Fused causal convolution, normalized Q/K preparation and gated recurrence."""

from functools import lru_cache

from ..native.capture import launch
import torch
import tilelang
from tilelang.arm_sme import language as T

from .pointwise import project, words
from .vectors import s, op, read, rounded, store, sigmoid, silu, mul, scale, group_sum


@lru_cache(None)
def convolution(width, dilation):
    """Ring of the preceding 3*d samples. Each four-tap window ends at X[i]."""
    m = T.dynamic("m")
    span = 3 * dilation

    def update(x, h, w, y, i, j, p, pg, ph):
        a = read(h[p, j], pg)
        acc = mul(a, s.load(w[0, j], pg), pg)
        for tap in [1, 2]:
            a = read(h[(p + tap * dilation) % span, j], pg)
            acc = op("svmla_f32_x", pg, acc, a, s.load(w[tap, j], pg))
        last = read(x[i, j], pg)
        acc = op("svmla_f32_x", pg, acc, last, s.load(w[3, j], pg))
        store(y[i, j], silu(rounded(acc, pg), pg), pg)
        s.store(h[p, j], ph, s.load(x[i, j], ph))

    @T.prim_func
    def main(
        X: T.Tensor((m, width), T.uint16),
        H: T.Tensor((span, width), T.uint16),
        W: T.Tensor((4, width), T.float32),
        Y: T.Tensor((m, width), T.uint16),
        offset: T.int32,
    ):
        with T.Kernel(1):
            pg = s.predicate()
            ph = s.predicate(16, count=16)
            for i in T.serial(m):
                p = (i + offset) % span
                for j in T.serial(width // 16):
                    update(X, H, W, Y, i, j * 16, p, pg, ph)

    return tilelang.compile(main, target="sme2")


def conv(x, w, state, offset, dilation=1):
    n = x.shape[1]
    if state.get("conv") is None:
        state["conv"] = torch.zeros(3 * dilation, n, dtype=torch.uint16)
    y = torch.empty(x.shape, dtype=x.dtype)
    launch("convolution", convolution(n, dilation), words(x), state["conv"], w, words(y), offset)
    return y


@lru_cache(None)
def prepare_delta(heads, kh, d):
    m = T.dynamic("m")

    def normalize(q, x, t, h, start, pg, factor):
        s.zero()
        with T.serial(d // 64) as j:
            a = s.join(*(read(x[t, start + j * 64 + 16 * g], pg) for g in range(4)))
            s.mla(0, a, a, pairwise=True)
        ss = group_sum(s.read_group(0), pg)
        inv = factor / T.sqrt(ss + 1e-6)
        with T.serial(d // 16) as j:
            s.store(q[t * kh + h, j * 16], pg, scale(read(x[t, start + j * 16], pg), inv, pg))

    @T.prim_func
    def main(
        X: T.Tensor((m, (2 * kh + heads) * d), T.uint16),
        AB: T.Tensor((m, 2 * heads), T.bfloat16),
        Bias: T.Tensor((heads,), T.float32),
        A: T.Tensor((heads,), T.float32),
        Q: T.Tensor((m * kh, d), T.float32),
        K: T.Tensor((m * kh, d), T.float32),
        V: T.Tensor((m * heads, d), T.float32),
        Decay: T.Tensor((m * heads,), T.float32),
        Beta: T.Tensor((m * heads,), T.float32),
        tokens: T.int32,
    ):
        with T.Kernel(1):
            pg = s.predicate()
            for t in T.serial(tokens):
                for h in T.serial(kh):
                    normalize(Q, X, t, h, h * d, pg, d**-0.5)
                    normalize(K, X, t, h, (h + kh) * d, pg, 1.0)
                for h in T.serial(heads):
                    a = T.cast(AB[t, h], "float32") + Bias[h]
                    sp = T.max(a, 0.0) + T.log(1.0 + T.exp(-T.max(a, -a)))
                    Decay[t * heads + h] = T.exp(A[h] * sp)
                    Beta[t * heads + h] = T.cast(T.cast(1.0 / (1.0 + T.exp(-T.cast(AB[t, h + heads], "float32"))), "bfloat16"), "float32")
                    for j in T.serial(d // 16):
                        s.store(V[t * heads + h, j * 16], pg, read(X[t, (2 * kh + h) * d + j * 16], pg))

    return tilelang.compile(main, target="sme2")


@lru_cache(None)
def gated_norm(d, eps, activation):
    if activation not in ("silu", "sigmoid"):
        raise ValueError(f"Unsupported recurrent gate {activation}")
    gate = sigmoid if activation == "sigmoid" else silu
    m = T.dynamic("m")

    @T.prim_func
    def main(X: T.Tensor((m, d), T.float32), Z: T.Tensor((m, d), T.uint16), W: T.Tensor((d,), T.uint16), Y: T.Tensor((m, d), T.uint16)):
        with T.Kernel(1):
            pg = s.predicate()
            for i in T.serial(m):
                s.zero()
                # The reference casts the recurrent output to BF16 before RMSNorm.
                with T.serial(d // 64) as j:
                    a = s.join(*(rounded(s.load(X[i, 64 * j + 16 * g], pg), pg) for g in range(4)))
                    s.mla(0, a, a, pairwise=True)
                inv = 1.0 / T.sqrt(group_sum(s.read_group(0), pg) / d + eps)
                for j in T.serial(d // 16):
                    x = rounded(scale(rounded(s.load(X[i, 16 * j], pg), pg), inv, pg), pg)
                    weighted = rounded(mul(x, read(W[16 * j], pg), pg), pg)
                    store(Y[i, 16 * j], mul(weighted, gate(read(Z[i, 16 * j], pg), pg), pg), pg)

    return tilelang.compile(main, target="sme2")


def linear_attention(module, x, cache, offset):
    layer = module.layer
    heads, kh, d = module.heads, module.kheads, module.dim
    m = len(x)
    mixed, z = project(layer.in_proj_qkvz, x).split([(2 * kh + heads) * d, heads * d], -1)
    ab = project(layer.in_proj_ab, x)
    raw = conv(mixed, module.conv_weight.T, cache, offset)
    q = torch.empty(m * kh, d)
    k = torch.empty_like(q)
    v = torch.empty(m * heads, d)
    decay = torch.empty(m * heads)
    beta = torch.empty_like(decay)
    launch("prepare_delta", prepare_delta(heads, kh, d), words(raw), ab, module.bias32, module.decay_weight, q, k, v, decay, beta, m)
    if "state" not in cache:
        cache["state"] = torch.zeros(heads, d, d)
    state = cache["state"]
    out = torch.empty_like(v)
    if m == 1:
        launch("gated_delta", module.kernel, q, k, v, decay, beta, state, out)
    else:
        module.sequence(q, k, v, decay, beta, state, out.view(m, heads, d), module.workers)
    y = torch.empty(m * heads, d, dtype=torch.bfloat16)
    launch(
        "gated_norm",
        gated_norm(d, layer.norm.variance_epsilon, layer.norm.activation),
        out,
        words(z).view(-1, d),
        words(layer.norm.weight),
        words(y),
    )
    return project(layer.out_proj, y.view(m, heads * d))
