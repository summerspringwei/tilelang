"""Check all elements of the read reductions and the streaming copies."""

import pytest
import torch

from examples.arm_sme.bandwidth import stream
from examples.arm_sme.bandwidth_metal import metal_stream
from tilelang.testing import requires_sme


@requires_sme(2)
@pytest.mark.parametrize("mode", ["read", "ntread", "copy", "ntcopy", "ntboth"])
@pytest.mark.parametrize("groups,ahead", [(1, 0), (4, 3)])
def test_stream(svl512, mode, groups, ahead):
    x = torch.randint(-3, 4, (2, 19, groups, 64), dtype=torch.float32)
    expected = x.sum(1, keepdim=True) if mode in ("read", "ntread") else x
    y = torch.full_like(expected, float("nan"))
    stream(mode, groups, ahead)(x, y, 2)
    assert torch.equal(y, expected)


@requires_sme(2)
def test_prefetch_guard(svl512):
    x = torch.ones((1, 3, 4, 64))
    with pytest.raises(RuntimeError):
        stream("ntread", 4, 3)(x, torch.empty_like(x[:, :1]), 1)


@pytest.mark.skipif(not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"), reason="Needs Metal shader support")
@pytest.mark.parametrize("lanes", [1, 4])
def test_metal_read(lanes):
    x = torch.randint(-3, 4, (17, 512, lanes), dtype=torch.float32)
    y = torch.empty_like(x[0], device="mps")
    metal_stream(x.numel(), 17, lanes)(x.to("mps"), y)
    assert torch.equal(y.cpu(), x.sum(0))
