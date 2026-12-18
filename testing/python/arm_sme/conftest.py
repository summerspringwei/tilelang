"""Probe the actual streaming length before running fixed-width schedules."""

import pytest
import torch

import tilelang
from tilelang.arm_sme import language as T
from tilelang.arm_sme.toolchain import available


@pytest.fixture(scope="module")
def svl512():
    if not available(2):
        pytest.skip("Requires SME2")

    @T.prim_func
    def main(L: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            L[0] = T.cast(T.sme.lanes(), "int32")

    size = torch.empty(1, dtype=torch.int32)
    tilelang.compile(main, target="sme2")(size)
    if int(size.item()) != 16:
        pytest.skip("This schedule requires 512-bit streaming vectors")
