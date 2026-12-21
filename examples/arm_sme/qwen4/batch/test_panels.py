"""Check every logit bit against the original single-row DOT schedules."""

import pytest
import torch

from tilelang.testing import requires_sme
from ..mopa import panel
from ..quant import gemv
from ..quant.packing import table
from . import panels

pytestmark = requires_sme(2)


@pytest.mark.parametrize("batch", [2, 3, 4, 5, 6, 7, 8])
def test_rows(batch):
    gen = torch.Generator().manual_seed(42)
    n, k, workers = 256, 512, 2
    x = torch.randn(batch, k, generator=gen).bfloat16()
    x[0, :128] = 0
    y = torch.empty(batch, n, dtype=torch.bfloat16)
    ref = torch.empty_like(y)
    w = torch.randn(n // 64, k // 2, 128, generator=gen).bfloat16()
    for i in range(batch):
        panel(n, k, workers, decode=True)(x[i : i + 1], w, ref[i : i + 1], workers)
    for outer in (True, False):
        panels.bf16(batch, n, k, workers, outer=outer)(x, w, y, workers)
        assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
    w = torch.randint(256, (1, n // 64, k // 4, 128), generator=gen, dtype=torch.uint8)
    sc = torch.rand(1, n // 64, k // 128, 64, generator=gen)
    a = x.view(torch.uint16)
    for i in range(batch):
        gemv.dense(n, k)(a[i], w, sc, table(), ref[i : i + 1], workers)
    panels.q4(batch, n, k, workers)(a.flatten(), w, sc, table(), y, workers)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
