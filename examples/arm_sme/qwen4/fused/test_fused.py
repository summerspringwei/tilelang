"""Unit comparisons for the TileLang-only arithmetic path."""

from types import SimpleNamespace
import torch
import pytest

pytest.importorskip("transformers.models.qwen4_moe")
from tilelang.testing import requires_sme
from .pointwise import activate, normalize, words, inject
from .moe import route, gather, reduce_experts

pytestmark = requires_sme(2)


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        yield


def test_mix_ops():
    x = torch.randn(5, 1024).bfloat16()
    w = SimpleNamespace(weight=torch.randn(1024).bfloat16(), group_size=256, eps=1e-6)
    ref = torch.nn.functional.rms_norm(x.float().view(-1, 256), (256,), eps=w.eps).view_as(x) * (1 + w.weight.float())
    torch.testing.assert_close(normalize(x, w).float(), ref, rtol=0.005, atol=1e-5)
    a = torch.randn(5, 256).bfloat16()
    g = torch.randn(5, 4).bfloat16()
    torch.testing.assert_close(inject(x, a, g), x + (2 * torch.sigmoid(g / 4).unsqueeze(-1) * a.unsqueeze(-2)).flatten(1))
    torch.testing.assert_close(activate(x, x, "swiglu"), torch.nn.functional.silu(x) * x)


@pytest.mark.parametrize("m", [1, 35])
@pytest.mark.parametrize("compact", [True, False])
def test_schedule(m, compact):
    x = torch.randn(m, 32).bfloat16()
    ids = torch.empty(16 * m * 8, dtype=torch.int32)
    sel = torch.zeros_like(ids)
    back = torch.empty(m, 8, dtype=torch.int32)
    size = torch.zeros(1, dtype=torch.int32)
    w = torch.empty(m, 8, dtype=torch.bfloat16)
    route(32, 8, m >= 8)(x, w, ids, sel, back, size)
    rows = 16 if m >= 8 else 1
    assert (x.gather(1, ids[back // rows].long()) == x.topk(8).values).all()
    torch.testing.assert_close(w, x.topk(8).values.float().softmax(1).bfloat16())
    a = torch.empty(int(size[0]) * rows, 32, dtype=torch.float16 if compact else torch.bfloat16)
    gather(32, compact)(words(x), sel[: len(a)], a.view(torch.uint16))
    torch.testing.assert_close(a[back].float(), x[:, None].expand(-1, 8, -1).float())
    v = torch.randn(len(a), 32)
    g = torch.randn(m, 1).bfloat16()
    out = torch.empty_like(x)
    reduce_experts(32, 8, compact)(v if compact else words(v.bfloat16()), back, w, words(x), g, words(out))
    expected = (v.bfloat16()[back] * w.unsqueeze(-1)).sum(1) + g.sigmoid() * x
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("dilation", [1, 3])
def test_history(dilation):
    from .linear import conv
    from ..delta import causal_silu

    x = torch.randn(18, 256).bfloat16()
    w = torch.randn(4, 256)
    h = {}
    z = torch.cat([conv(x[:13], w, h, 0, dilation), conv(x[13:], w, h, 13, dilation)])
    ref = causal_silu(x.T.unsqueeze(0), w.T, 18, dilation)[0].T
    torch.testing.assert_close(z, ref, atol=0.008, rtol=0.01)


@pytest.mark.parametrize("tokens", [1, 21])
def test_index_and_causal_attention(tokens):
    from .attention import pool, select, attention

    n = 21
    q = torch.randn(tokens, 4, 128).bfloat16()
    k = torch.randn(n, 1, 128).bfloat16()
    pooled = torch.empty(n // 4, 1, 128).bfloat16()
    pool(4, 128)(words(k[:20]).view(5, 4, 128), words(pooled))
    torch.testing.assert_close(pooled, k[:20].view(5, 4, 128).mean(1, keepdim=True))
    ids = torch.empty(tokens, 11, dtype=torch.int32)
    select(4, 128, 4, 8)(q, pooled, torch.empty(n // 4), ids, n - tokens)
    v = torch.randn_like(k)
    gate = torch.randn_like(q)
    out = torch.empty_like(q)
    attention(4, 1, 128, 4, 4)(q, k, words(v), words(gate), ids, torch.empty(4, 16), words(out), 4)
    for i in range(tokens):
        count = n - tokens + i + 1
        complete = count // 4
        look = ids[i, : min(8, complete * 4) + count % 4]
        assert (look >= 0).all() and (look < count).all()
        if complete > 2:
            ref_scores = (q[i].float() @ pooled[:complete, 0].float().T).relu().sum(0)
            assert set(look[:8:4].div(4, rounding_mode="floor").tolist()) == set(ref_scores.topk(2).indices.tolist())
        scores = (q[i] @ k[look, 0].T) / (128**0.5)
        ref = (scores.float().softmax(-1).bfloat16() @ v[look, 0]) * gate[i].sigmoid()
        torch.testing.assert_close(out[i], ref, atol=0.008, rtol=0.01)
