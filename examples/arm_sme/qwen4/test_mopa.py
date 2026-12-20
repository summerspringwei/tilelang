"""Numerics of packed panels, tails, fused output conversion and expert routing."""

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_moe")
from tilelang.testing import requires_sme

from .mopa import pack_panel, panel
from .optimized import GroupedMLP, PanelExperts, PanelLinear, group_routes, prepare
from .layers import unpack_weight
from .kernels import gated_delta


@pytest.fixture(autouse=True)
def rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        yield


def test_group_routes():
    ids = torch.cat((torch.zeros(40, 1, dtype=torch.int32), torch.randint(1, 12, (40, 4), dtype=torch.int32)), dim=1)
    gather, inverse, experts = group_routes(ids)
    assert inverse.unique().numel() == ids.numel()
    torch.testing.assert_close(gather[inverse], torch.arange(40).repeat_interleave(5))
    torch.testing.assert_close(experts[inverse // 16], ids.flatten())
    assert experts.tolist().count(0) == 3


@requires_sme(2)
@pytest.mark.parametrize("m", [1, 2, 15, 16, 17, 35, 64])
@torch.inference_mode()
def test_dense(m):
    linear = torch.nn.Linear(2048, 512, bias=False, dtype=torch.bfloat16)
    fast = PanelLinear(linear)
    x = torch.randn((m, 2048), dtype=torch.bfloat16)
    if m > 1:
        padded = torch.nn.functional.pad(x, (0, 0, 0, -m % 16))
        torch.testing.assert_close(prepare(x, 2048), pack_panel(padded, 16), rtol=0, atol=0)
    torch.testing.assert_close(fast(x).float(), x.float() @ linear.weight.float().T, atol=0.005, rtol=0.005)


@requires_sme(2)
@torch.inference_mode()
def test_parallel_tail():
    x = torch.randn(35, 512, dtype=torch.bfloat16)
    w = torch.randn(512, 512, dtype=torch.bfloat16)
    y = torch.empty(48, 512, dtype=torch.bfloat16)
    panel(512, 512, 4)(prepare(x, 512), pack_panel(w, 64), y, 4)
    torch.testing.assert_close(y[:35].float(), x.float() @ w.float().T, atol=0.002, rtol=0.005)
    assert not y[35:].any()


@requires_sme(2)
def test_mopa_fp8_alphabet():
    codes = torch.arange(256, dtype=torch.uint8)
    codes[127] = codes[255] = 0
    weights = codes.view(torch.float8_e4m3fn).view(1, 256, 1).expand(1, 256, 128).contiguous()
    proj = PanelExperts(weights, torch.ones(1, 2, 1), True)
    x = torch.eye(128, dtype=torch.float16)
    for prompt in (False, True):
        out = torch.empty(128, 256)
        blocks = 8 if prompt else 128
        xp = prepare(x.view(torch.bfloat16), 128).view(blocks, -1) if prompt else x
        f = proj.prompt if prompt else proj.single
        f(xp.view(torch.uint16), proj.weight, proj.scales, torch.zeros(blocks, dtype=torch.int32), out, 4 if prompt else 1)
        torch.testing.assert_close(out, weights[0].float().T, atol=0, rtol=0)


@requires_sme(2)
@pytest.mark.parametrize("compact", [True, False])
def test_routed(compact):
    def projection(n, k):
        w = (torch.randn(7, n, k) * 10).to(torch.float8_e4m3fn)
        scales = torch.rand(7, n // 128, k // 128) * 0.005
        return PanelExperts(w, scales, compact), unpack_weight(w, scales).float()

    gate, a = projection(256, 256)
    down, b = projection(256, 128)
    model = GroupedMLP(gate, down)
    for m in (1, 7, 8, 35):
        ids = torch.randint(0, 7, (m, 3))
        ids[:, 0] = 1
        weights = torch.randn(m, 3).softmax(1).bfloat16()
        x = torch.randn(m, 256, dtype=torch.bfloat16)
        y = model(x, ids, weights)
        left, right = (a[ids] @ x.float()[:, None, :, None]).squeeze(-1).chunk(2, dim=-1)
        hidden = torch.nn.functional.silu(left) * right
        ref = ((b[ids] @ hidden.unsqueeze(-1)).squeeze(-1) * weights.unsqueeze(-1)).sum(1)
        assert torch.nn.functional.cosine_similarity(y.float(), ref).min() > 0.999
    with pytest.raises(RuntimeError):
        gate(torch.zeros(16, 256, dtype=torch.bfloat16), torch.tensor([7], dtype=torch.int32), True)


@requires_sme(2)
def test_gated_sequence():
    seq = gated_delta(4, 64, 2, 4)
    step = gated_delta(4, 64, 2)
    q, k = torch.randn(2, 13, 2, 64) * 0.1
    d, b = torch.rand(2, 13, 4)
    v = torch.randn(13, 4, 64)
    state = torch.randn(4, 64, 64)
    ref = state.clone()
    expected = torch.empty_like(v)
    for i in range(13):
        step(q[i], k[i], v[i], d[i], b[i], ref, expected[i])
    out = torch.empty_like(v)
    seq(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), d.flatten(), b.flatten(), state, out, 4)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(state, ref, rtol=0, atol=0)


@pytest.mark.parametrize("length,dilation", [(1, 1), (1, 3), (17, 1), (35, 3)])
def test_conv_accumulation(length, dilation):
    from .delta import causal_silu

    x = torch.randn(1, 128, length + 2).bfloat16()
    w = torch.randn(128, 1, 4).bfloat16().float()
    ref = causal_silu(x, w, length, dilation)
    fast = causal_silu(x, w[:, 0].T.contiguous().T, length, dilation)
    torch.testing.assert_close(fast, ref, rtol=0, atol=0)
