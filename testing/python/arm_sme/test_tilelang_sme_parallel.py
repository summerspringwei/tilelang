"""The host partitions independent calls before entering streaming mode."""

import pytest
import torch

import tilelang
from tilelang.arm_sme import language as T
from tilelang.testing import requires_sme


@requires_sme(2)
def test_private_za_and_worker_status():
    @T.prim_func
    def main(X: T.Tensor((8, 64), T.float32), Y: T.Tensor((8, 64), T.float32), task: T.int32):
        with T.Kernel(1):
            if task >= 8 or task < 0 or T.sme.lanes() != 16:
                T.evaluate(T.ret(-1))
            pg = T.sme.predicate(32, group=4)
            T.sme.zero()
            a = T.sme.load(X[task, 0], pg, 4)
            T.sme.mla(0, a, T.sme.dup(3.0))
            T.sme.store(Y[task, 0], pg, T.sme.read_group(0), 4)

    launch = tilelang.compile(main.with_attr("tl.sme_parallel", "task"), target="sme2")
    x = torch.randn(8, 64)
    y = torch.zeros_like(x)
    launch(x, y, 1)
    torch.testing.assert_close(y[0], 3 * x[0])
    assert not y[1:].any()
    for _ in range(10):
        x.uniform_()
        launch(x, y, 8)
        torch.testing.assert_close(y, 3 * x)
    for count in (0, 9):
        with pytest.raises(RuntimeError):
            launch(x, y, count)
