"""Numerical checks for aliasing ZA views, predication, and ZT0."""

import pytest
import torch

import tilelang
from tilelang.arm_sme import language as T
from tilelang.testing import requires_sme


@requires_sme()
def test_slice_transpose():
    @T.prim_func
    def main(A: T.Tensor((4, 4), "float32"), B: T.Tensor((4, 4), "float32")):
        with T.Kernel(1):
            pg = T.sme.predicate(count=4)
            T.sme.zero(255)
            for i in T.serial(4):
                v = T.sme.load(A[i, 0], pg)
                T.sme.write_slice(0, i, pg, v)
            for j in T.serial(4):
                col = T.sme.read_slice(0, j, pg, T.sme.dup(0.0), vertical=True)
                T.sme.store(B[j, 0], pg, col)

    a = torch.randn(4, 4)
    b = torch.empty_like(a)
    tilelang.compile(main, target="sme")(a, b)
    torch.testing.assert_close(b, a.T)


@requires_sme(2)
def test_group_predicate():
    @T.prim_func
    def main(A: T.Tensor((8,), "float32"), B: T.Tensor((8,), "float32")):
        with T.Kernel(1):
            p = T.sme.predicate(count=7, group=2)
            v = T.sme.load(A[0], p, 2)
            T.sme.zero()
            T.sme.write_group(0, v, 2)
            T.sme.add_group(0, v, 2)
            T.sme.mla(0, v, T.sme.dup(3.0), group=2, subtract=True)
            T.sme.store(B[0], p, T.sme.read_group(0, 2), 2)

    a = torch.randn(8)
    b = torch.full_like(a, 42)
    tilelang.compile(main, target="sme2")(a, b)
    torch.testing.assert_close(b[:7], -a[:7])
    assert b[-1] == 42


@requires_sme(2)
def test_zt0():
    @T.prim_func
    def main(L: T.Tensor((16,), "float32"), I: T.Tensor((16,), "uint8"), B: T.Tensor((4,), "float32"), C: T.Tensor((16,), "float32")):
        with T.Kernel(1):
            T.sme.load_zt(L[0])
            v = T.sme.load(I[0], T.sme.predicate(8, count=16))
            y = T.sme.lookup(v, 0)
            T.sme.store(B[0], T.sme.predicate(count=4), y)
            T.sme.store_zt(C[0])
            T.sme.zero_zt()

    lut = torch.randn(16)
    indices = torch.full((16,), 0x33, dtype=torch.uint8)
    b, c = torch.empty(4), torch.empty(16)
    tilelang.compile(main, target="sme2")(lut, indices, b, c)
    torch.testing.assert_close(b, lut[3].expand(4))
    torch.testing.assert_close(c, lut)


@requires_sme(2)
def test_dot():
    @T.prim_func
    def main(A: T.Tensor((32,), "int8"), B: T.Tensor((8,), "int32")):
        with T.Kernel(1):
            T.sme.zero()
            v = T.sme.load(A[0], T.sme.predicate(8, count=32, group=2), 2)
            T.sme.dot(0, v, T.sme.dup(1, "int8"), group=2)
            T.sme.store(B[0], T.sme.predicate(count=8, group=2), T.sme.read_group(0, 2, "int32"), 2)

    a = torch.randint(-7, 7, (32,), dtype=torch.int8)
    b = torch.empty(8, dtype=torch.int32)
    tilelang.compile(main, target="sme2")(a, b)
    torch.testing.assert_close(b, a.view(8, 4).sum(1).int())


@requires_sme()
def test_tile_aliases():
    @T.prim_func
    def main(A: T.Tensor((4, 4), "float32"), B: T.Tensor((4, 4), "float32")):
        with T.Kernel(1):
            a = T.sme.ZATile(1)
            b = T.sme.ZATile(2)
            a.load(A[0, 0], 4, 4, transpose=True)
            b.clear()
            a.store(B[0, 0], 4, 4)

    a = torch.randn(4, 4)
    b = torch.empty_like(a)
    tilelang.compile(main, target="sme")(a, b)
    torch.testing.assert_close(b, a.T)


@requires_sme()
def test_save_restore_array():
    @T.prim_func
    def main(A: T.Tensor((256,), "uint8"), B: T.Tensor((256,), "uint8"), L: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            L[0] = T.cast(T.sme.lanes(8), "int32")
            T.sme.load_array(0, A[0])
            T.sme.store_array(0, B[0])

    a = torch.arange(256, dtype=torch.uint8)
    b, size = torch.zeros_like(a), torch.empty(1, dtype=torch.int32)
    tilelang.compile(main, target="sme")(a, b, size)
    assert 16 <= size.item() <= 256
    torch.testing.assert_close(b[: size.item()], a[: size.item()])


@requires_sme(2)
def test_int4_projection(svl512):
    from examples.arm_sme.linear_int4 import check

    check()


@requires_sme(2)
def test_mixed_dot_with_initial_values():
    @T.prim_func
    def main(A: T.Tensor((32,), "int8"), B: T.Tensor((8,), "int32")):
        with T.Kernel(1):
            p = T.sme.predicate(8, count=32, group=2)
            v = T.sme.load(A[0], p, 2)
            T.sme.write_group(0, v, 2, "int8")
            v2 = T.sme.read_group(0, 2, "int8")
            ones = T.sme.dup(1, "int32")
            T.sme.add_write(0, T.sme.join(ones, ones), T.sme.dup(5, "int32"), group=2)
            T.sme.dot(0, v2, T.sme.dup(201, "uint8"), group=2, mixed=True)
            T.sme.store(B[0], T.sme.predicate(count=8, group=2), T.sme.read_group(0, 2, "int32"), 2)

    a = torch.randint(-120, 120, (32,), dtype=torch.int8)
    b = torch.empty(8, dtype=torch.int32)
    tilelang.compile(main, target="sme2")(a, b)
    torch.testing.assert_close(b, 6 + 201 * a.view(8, 4).sum(1).int())


@requires_sme(2)
def test_mixed_outer_product():
    @T.prim_func
    def main(A: T.Tensor((16,), "int8"), B: T.Tensor((16,), "uint8"), C: T.Tensor((4, 4), "int32")):
        with T.Kernel(1):
            tile = T.sme.ZATile(2, "int32")
            tile.clear()
            pg = T.sme.predicate(8, count=16)
            a = T.sme.load(A[0], pg)
            b = T.sme.load(B[0], pg)
            tile.mopa(pg, pg, a, b, "int8", mixed=True, subtract=True)
            tile.store(C[0, 0], 4, 4)

    a = torch.randint(-128, 128, (16,), dtype=torch.int8)
    b = torch.randint(128, 256, (16,), dtype=torch.uint8)
    c = torch.empty(4, 4, dtype=torch.int32)
    tilelang.compile(main, target="sme2")(a, b, c)
    torch.testing.assert_close(c, -(a.view(4, 4).float() @ b.view(4, 4).T.float()).int())


@requires_sme(2)
def test_binary_product_and_bias():
    @T.prim_func
    def main(A: T.Tensor((4,), "uint32"), B: T.Tensor((4, 4), "int32"), C: T.Tensor((4, 4), "int32")):
        with T.Kernel(1):
            tile = T.sme.ZATile(0, "int32")
            tile.clear()
            pg = T.sme.predicate(count=4)
            a = T.sme.load(A[0], pg)
            T.sme.bmopa(0, pg, pg, a, a)
            tile.store(B[0, 0], 4, 4)
            T.sme.add_vector(0, pg, pg, a, dtype="uint32")
            tile.store(C[0, 0], 4, 4)

    words = [0, 1, 2, 7]
    b, c = tilelang.compile(main, target="sme2", out_idx=[1, 2])(torch.tensor(words, dtype=torch.uint32))
    matches = torch.tensor([[32 - (x ^ y).bit_count() for y in words] for x in words], dtype=torch.int32)
    torch.testing.assert_close(b, matches)
    torch.testing.assert_close(c, matches + torch.tensor(words, dtype=torch.int32))


@requires_sme(2)
def test_negative_dynamic_remainder():
    @T.prim_func
    def main(L: T.Tensor((1,), "int32"), B: T.Tensor((512,), "float32")):
        with T.Kernel(1):
            p = T.sme.predicate(count=L[0], group=2)
            z = T.sme.dup(0.0)
            T.sme.store(B[0], p, T.sme.join(z, z), 2)

    kernel = tilelang.compile(main, target="sme2")
    b = torch.ones(512)
    kernel(torch.tensor([-1], dtype=torch.int32), b)
    torch.testing.assert_close(b, torch.ones_like(b))
    kernel(torch.tensor([3], dtype=torch.int32), b)
    assert b[:3].sum() == 0 and b[3:].sum() == b.numel() - 3


@requires_sme(2)
@pytest.mark.parametrize("group", [1, 2, 4])
def test_non_temporal_load(svl512, group):
    n = group * 16

    @T.prim_func
    def main(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32")):
        with T.Kernel(1):
            pg = T.sme.predicate(group=group)
            v = T.sme.load(A[0], pg, group, streaming=True)
            T.sme.store(B[0], pg, v, group)

    a = torch.randn(n)
    b = torch.full_like(a, float("nan"))
    kernel = tilelang.compile(main, target="sme2")
    assert "svldnt1_f32" in kernel.get_kernel_source()
    kernel(a, b)
    assert torch.equal(a, b)
