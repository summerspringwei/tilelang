"""SME resolution and lowering must not require an Arm compiler or CPU."""

import pytest

import tilelang
from tilelang import tvm
from tilelang.arm_sme import language as T
from tilelang.arm_sme import toolchain
from tilelang.backend import create_backend_context, get_backend


@pytest.mark.parametrize("key", ["sme", "sme2"])
def test_variant(key):
    config = {"kind": "c", "keys": [key, "cpu"]}
    for target in (key, {"kind": key}, config, tvm.target.Target(config)):
        ctx = create_backend_context(target)
        assert ctx.module.name == "arm_sme"
        assert key in ctx.target.keys
        assert ctx.execution_backend.name == "cython"
        assert ctx.module.device_codegens["c"] is get_backend("cpu").device_codegens["c"]
        assert not get_backend("cpu").matches(ctx.target)
    assert create_backend_context("c").module.name == "cpu"
    assert create_backend_context("llvm").module.name == "cpu"
    with pytest.raises(ValueError, match="cython"):
        create_backend_context(key, execution_backend="tvm_ffi")


def test_unavailable_host(monkeypatch):
    monkeypatch.setattr(toolchain, "available", lambda version: False)
    with pytest.raises(RuntimeError, match="SME2"):
        toolchain.compile_flags(create_backend_context("sme2").target)


def _copy():
    @T.prim_func
    def main(A: T.Tensor((64,), T.float32), B: T.Tensor((64,), T.float32)):
        with T.Kernel(1):
            pg = T.sme.predicate(group=4, count=64)
            T.sme.zero()
            T.sme.write_group(0, T.sme.load(A[0], pg, 4))
            T.sme.store(B[0], pg, T.sme.read_group(0), 4)

    return main


def test_source():
    code = tilelang.lower(_copy(), target="sme2").kernel_source
    assert "#include <arm_sme.h>" in code
    assert '__arm_locally_streaming __arm_new("za", "zt0")' in code
    assert "svwhilelt_c32_u64" in code
    assert "svld1_f32_x4" in code and "svst1_f32_x4" in code
    assert code.index("svzero_za") < code.index("svwrite_za32") < code.index("svread_za32")


@pytest.mark.parametrize("target", ["sme", "c"])
def test_wrong_target(target):
    with pytest.raises(Exception, match="requires target"):
        tilelang.lower(_copy(), target=target)


@pytest.mark.parametrize("key", ["tl.cpu_parallel", "tl.force_let_inline"])
def test_incompatible_pass(key):
    with tvm.transform.PassContext(config={key: True}), pytest.raises(ValueError, match=key):
        tilelang.lower(_copy(), target="sme2")


def test_immediates():
    with pytest.raises(ValueError, match="tile"):
        T.sme.mopa(4, None, None, None, None)
    with pytest.raises(ValueError, match="lane"):
        T.sme.mla(0, None, None, lane=4)
    with pytest.raises(ValueError, match="group"):
        T.sme.predicate(group=3)
    with pytest.raises(ValueError, match="identifier"):
        T.sme.acle("not_an_intrinsic()")
    with pytest.raises(ValueError, match="nonnegative"):
        T.sme.predicate(count=-1)
    with pytest.raises(ValueError, match="halfword"):
        T.sme.mopa(0, None, None, None, None, dtype="int16", mixed=True, acc_bits=32)
    with pytest.raises(ValueError, match="Vertical dot"):
        T.sme.dot(0, None, None, vertical=True)
    with pytest.raises(ValueError, match="incompatible"):
        T.sme.ZATile(0).mopa(None, None, None, None, dtype="int8")


def test_table_bounds():
    table = tvm.tirx.decl_buffer((2, 8), "float32")
    with pytest.raises(ValueError, match="64 contiguous bytes"):
        T.sme.load_zt(table[0, 1])
    with pytest.raises(ValueError, match="64 contiguous bytes"):
        T.sme.store_zt(table[1, 0])
