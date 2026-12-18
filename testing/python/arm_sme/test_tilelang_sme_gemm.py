"""End-to-end MOPA tests including ragged panels and accumulation."""

import pytest
import torch

import tilelang
from tilelang.arm_sme import language as T
from tilelang.testing import requires_sme


def gemm(m, n, k, ta, tb, clear, dtype, accum):
    @T.prim_func
    def main(
        A: T.Tensor((k, m) if ta else (m, k), dtype),
        B: T.Tensor((n, k) if tb else (k, n), dtype),
        C: T.Tensor((m + 2, n + 2), accum),
    ):
        with T.Kernel(1):
            T.gemm(A, B, C[1 : m + 1, 1 : n + 1], ta, tb, clear_accum=clear)

    return main


@pytest.mark.parametrize(
    "dtype,accum,inst",
    [
        ("float32", "float32", "f32"),
        ("float16", "float32", "f16"),
        ("bfloat16", "float32", "bf16"),
        ("int8", "int32", "s8"),
        ("uint8", "int32", "u8"),
    ],
)
def test_select(dtype, accum, inst):
    func = gemm(25, 37, 13, True, False, True, dtype, accum)
    code = tilelang.lower(func, target="sme").kernel_source
    assert f"svmopa_za32_{inst}_m" in code
    assert "svcntw" in code and "svwhilelt" in code
    assert "svst1_hor_za32" in code


def test_plain_cpu():
    func = gemm(8, 8, 8, False, False, True, "float32", "float32")
    code = tilelang.lower(func, target="c").kernel_source
    assert "arm_sme" not in code and "svmopa" not in code


@requires_sme()
@pytest.mark.parametrize("ta,tb,clear", [(False, False, True), (True, False, False), (False, True, False), (True, True, True)])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "int8", "uint8"])
def test_gemm(dtype, ta, tb, clear):
    acc = "int32" if "int" in dtype else "float32"
    m, n, k = 25, 37, 13
    kernel = tilelang.compile(gemm(m, n, k, ta, tb, clear, dtype, acc), target="sme")
    low = 0 if dtype == "uint8" else -8
    a = torch.randint(low, 8, (m, k), dtype=getattr(torch, dtype))
    b = torch.randint(low, 8, (k, n), dtype=getattr(torch, dtype))
    c = torch.full((m + 2, n + 2), 7, dtype=getattr(torch, acc))
    ref = c.clone()
    ref[1:-1, 1:-1] = a.float() @ b.float() + (0 if clear else 7)
    kernel(a.T.contiguous() if ta else a, b.T.contiguous() if tb else b, c)
    torch.testing.assert_close(c, ref)


@pytest.mark.parametrize("dtype,inst", [("int16", "s16"), ("uint16", "u16")])
def test_halfword_select(dtype, inst):
    func = gemm(25, 37, 13, False, False, True, dtype, "int32")
    assert f"svmopa_za32_{inst}_m" in tilelang.lower(func, target="sme2").kernel_source
    assert "svmopa" not in tilelang.lower(func, target="sme").kernel_source


@requires_sme(2)
@pytest.mark.parametrize("dtype", ["int16", "uint16"])
def test_halfword_gemm(dtype):
    m, n, k = 17, 33, 15
    kernel = tilelang.compile(gemm(m, n, k, False, False, False, dtype, "int32"), target="sme2")
    low = -1024 if dtype == "int16" else 0
    a = torch.randint(low, 1024, (m, k), dtype=torch.int32).to(getattr(torch, dtype))
    b = torch.randint(low, 1024, (k, n), dtype=torch.int32).to(getattr(torch, dtype))
    c = torch.full((m + 2, n + 2), 7, dtype=torch.int32)
    expected = c.clone()
    expected[1:-1, 1:-1] += (a.double() @ b.double()).int()
    kernel(a, b, c)
    torch.testing.assert_close(c, expected)


def test_scratch_limit_falls_back():
    func = gemm(128, 128, 256, False, True, True, "float32", "float32")
    assert "svmopa" not in tilelang.lower(func, target="sme2").kernel_source


@requires_sme()
def test_blocked_gemm():
    @T.prim_func
    def main(A: T.Tensor((64, 48), "float32"), B: T.Tensor((48, 64), "float32"), C: T.Tensor((64, 64), "float32")):
        with T.Kernel(2, 2) as (bx, by):
            acc = T.alloc_local((32, 32), T.float32)
            T.clear(acc)
            for k in T.serial(3):
                T.gemm(A[by * 32 : by * 32 + 32, k * 16 : k * 16 + 16], B[k * 16 : k * 16 + 16, bx * 32 : bx * 32 + 32], acc)
            T.copy(acc, C[by * 32, bx * 32])

    a, b = torch.randn(64, 48), torch.randn(48, 64)
    kernel = tilelang.compile(main, target="sme", out_idx=-1)
    assert "svmopa_za32_f32_m" in kernel.get_kernel_source()
    torch.testing.assert_close(kernel(a, b), a @ b, atol=1e-5, rtol=1e-5)
