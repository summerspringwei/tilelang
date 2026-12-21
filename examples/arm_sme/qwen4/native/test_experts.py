"""Validate the fused block scales, route partition and SwiGLU boundary."""

import torch
import pytest
from tilelang.testing import requires_sme
from ..optimized import PanelExperts
from ..fused.pointwise import swiglu, words
from .experts import grouped_experts, pack_widening

pytestmark = requires_sme(2)


@torch.inference_mode()
@pytest.mark.parametrize("widen,workers,depth,stream", [(False, 1, 4, 0), (False, 3, 2, 0), (True, 2, 4, 0), (False, 2, 4, 8)])
def test_expert_jobs(widen, workers, depth, stream):
    e, h, d = 5, 384, 256
    ids = torch.tensor([2, 1, 2, 4], dtype=torch.int32)

    def weight(n, k):
        w = (torch.randn(e, n, k) * 47).clamp(-448, 448).to(torch.float8_e4m3fn)
        sc = torch.rand(e, n // 128, k // 128) * 0.001
        module = PanelExperts(w, sc, True, fast_decode=True)
        return module, pack_widening(w.view(torch.int8)) if widen else module.weight

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        x = torch.randn(1, h).bfloat16()
        gu, gate = weight(d * 2, h)
        down, dw = weight(h, d)
    expected = down(swiglu(gu(x.expand(len(ids), h).half(), ids, False)), ids, False)
    y = torch.empty_like(expected)
    f = grouped_experts(e, len(ids), h, d, workers, 16, widen=widen, depth=depth, stream=stream)
    args = (words(x), gate, gu.scales, dw, down.scales, ids, y, workers)
    f(*args)
    if widen:
        assert ((y - expected).norm(dim=1) / expected.norm(dim=1)).max() < 0.005
    else:
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    ids[-1] = e
    with pytest.raises(RuntimeError):
        f(*args)


def test_schedule_constraints():
    for workers, pf in [(0, 16), (9, 16), (2, -1), (2, 512), (2, 5)]:
        with pytest.raises(ValueError):
            grouped_experts(256, 8, 2048, 512, workers, pf)


def test_vector_router_scores_and_ties():
    from .experts import route_one
    from ..fused.moe import route

    logits = torch.empty(1, 256, dtype=torch.bfloat16)
    scores = torch.empty(1, 8, dtype=torch.bfloat16)
    ids = torch.empty(8, dtype=torch.int32)
    back = torch.empty(1, 8, dtype=torch.int32)
    expected = [torch.empty_like(t) for t in (scores, ids, back)]
    original = route(256, 8, False)
    fast = route_one(256, 8)
    gen = torch.Generator().manual_seed(35)
    for i in range(64):
        logits.normal_(generator=gen)
        if i == 0:
            logits.zero_()
            logits[0, ::2] = -0.0
        elif i == 1:
            logits.fill_(-2)
            logits[0, ::32] = 2
        original(logits, expected[0], expected[1], torch.empty_like(ids), expected[2], torch.empty(1, dtype=torch.int32))
        fast(words(logits), scores, ids, back)
        for a, b in zip((scores, ids, back), expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
