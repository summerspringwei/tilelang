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
