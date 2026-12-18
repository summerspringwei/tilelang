"""Check both sides of the path switch with independently ordered weights."""

import pytest
import torch

import tilelang
from tilelang.testing import requires_sme
from examples.arm_sme.zastencil import pack, schedule, shapes, stencil


def test_shapes():
    with pytest.raises(ValueError, match="multiple of 256"):
        stencil("box", 3, 257)
    with pytest.raises(ValueError, match="coefficient"):
        pack("star", 1, 256, [1.0])
    assert schedule("star", 4, 1024) == "transpose"
    assert schedule("star", 4, 2048) == "direct"
    assert schedule("box", 2, 1024) == "ring"
    assert schedule("box", 2, 2048) == "direct"
    assert schedule("box", 3, 2048) == "dense"


@pytest.mark.parametrize(
    "kind,r,n,opcode",
    [
        ("star", 1, 256, "svmla_single"),
        ("star", 4, 2048, "svmla_lane"),
        ("star", 5, 256, "svread_ver"),
        ("box", 2, 256, "svwrite_hor"),
        ("box", 3, 2048, "svstnt1"),
        ("box", 5, 256, "svmopa"),
    ],
)
def test_source(kind, r, n, opcode):
    code = tilelang.lower(stencil(kind, r, n), target="sme2").kernel_source
    assert opcode in code
    assert "w_zastencil" not in code
    if n >= 2048:
        assert "svprfw" in code and "svstnt1" in code


@requires_sme(2)
@pytest.mark.parametrize("kind", ["star", "box"])
@pytest.mark.parametrize("r", range(1, 6))
@pytest.mark.parametrize("n", [256, 2048])
def test_stencil(kind, r, n, svl512):
    shape, _, out = shapes(kind, r, n)
    rng = torch.Generator().manual_seed(5)
    src = torch.rand(shape, generator=rng)
    width = 2 * r + 1
    offsets = [(i, j) for i in range(width) for j in range(width) if kind == "box" or i == r or j == r]
    weights = torch.randn(len(offsets), generator=rng)
    packed = pack(kind, r, n, weights)
    dst = torch.full(out, -99.0)
    kernel = tilelang.compile(stencil(kind, r, n), target="sme2")
    kernel(src, packed, dst)
    expected = torch.full_like(dst, -99.0)
    origin = r if kind == "star" else 0
    interior = expected[origin : origin + n, origin : origin + n]
    interior.zero_()
    for w, (i, j) in zip(weights.tolist(), offsets):
        interior.add_(src[i : i + n, j : j + n], alpha=w)
    torch.testing.assert_close(dst, expected, rtol=1e-5, atol=5e-5)
