"""Route overlap, tails, ID validation and original top-k output ordering."""

import pytest
import torch

from tilelang.testing import requires_sme
from ..native.experts import grouped_experts
from ..quant import gemv
from ..quant.packing import table
from .experts import routed

pytestmark = requires_sme(2)


@pytest.mark.parametrize("quant", [False, True])
def test_grouping(quant):
    batch, e, h, d, workers = 8, 16, 256, 128, 2
    # One expert in every row, plus groups of sizes 1 through 4.
    ids = torch.tensor([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 3, 4], [0, 4, 5], [0, 4, 6], [0, 7, 8], [0, 9, 10]], dtype=torch.int32)
    top = ids.shape[1]
    rng = torch.Generator().manual_seed(17)
    x = torch.randn(batch, h, generator=rng).bfloat16().view(torch.uint16)
    lut = table()

    def weights(n, k):
        if quant:
            w = torch.randint(256, (e, n // 64, k // 4, 128), generator=rng, dtype=torch.uint8)
            scales = torch.rand(e, n // 64, k // 128, 64, generator=rng) * 0.0003
        else:
            w = (torch.randn(e, n // 64, k // 2, 128, generator=rng) * 20).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.int8)
            scales = torch.rand(e, n // 128, k // 128, generator=rng) * 0.001
        return w, scales

    panels = (*weights(2 * d, h), *weights(h, d))
    out = torch.full((batch * top, h), float("nan"))
    ref = torch.empty_like(out)
    single = (gemv.experts if quant else grouped_experts)(e, top, h, d, workers)
    for i in range(batch):
        single(x[i] if quant else x[i : i + 1], *panels, ids[i], ref[i * top : (i + 1) * top], *([lut] if quant else []), workers)
    kernel = routed(batch, e, top, h, d, workers, quant)
    args = (x.flatten(), *panels, ids.flatten(), out, lut, workers)
    kernel(*args)
    assert torch.isfinite(out).all()
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
    for bad in (-1, e, 0):
        ids[1, 1] = bad
        with pytest.raises(RuntimeError):
            kernel(*args)
