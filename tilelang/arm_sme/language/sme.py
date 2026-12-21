"""Ordered ACLE operations for a locally streaming TileLang kernel.

ZA is function-local. Tile, slice and vector-group views alias the same
storage. Sizeless values stay in SSA bindings and must never be put in buffers.
Memory operands are indexed TileLang buffers, e.g. load(A[i, j], pg).
"""

from __future__ import annotations

import re

from tvm import DataType, tirx
from tvm.script.ir_builder import tirx as builder

from tilelang.language.builtin import access_ptr

_TYPES = {
    "float32": "f32",
    "float64": "f64",
    "float16": "f16",
    "bfloat16": "bf16",
    "int8": "s8",
    "uint8": "u8",
    "int16": "s16",
    "uint16": "u16",
    "int32": "s32",
    "uint32": "u32",
    "int64": "s64",
    "uint64": "u64",
}


def _imm(value, limit, name):
    if isinstance(value, tirx.IntImm):
        value = int(value)
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError(f"{name} must be a constant integer in [0, {limit})")
    return value


def _type(dtype):
    if str(dtype) not in _TYPES:
        raise ValueError(f"Unsupported SME vector dtype {dtype}")
    return _TYPES[str(dtype)]


def _group(n):
    if n not in (2, 4):
        raise ValueError("SME2 vector group size must be 2 or 4")
    return n


def acle(name, *args, result="handle", version=1):
    """Emit one ACLE intrinsic. Use result='void' for a side effect.

    The compiler checks the ACLE signature and optional ISA extensions.
    Pass pointers through T.access_ptr. Use version=2 for SME2 instructions.
    """
    if not re.fullmatch(r"sv[a-z0-9_]+", name) or version not in (1, 2):
        raise ValueError("Expected an ACLE sv identifier and SME version 1 or 2")
    op = tirx.op.Op.get("tl.sme2_acle" if version == 2 else "tl.sme_acle")
    call = tirx.call_intrin(result, op, tirx.StringImm(name), *args)
    if result == "void":
        builder.evaluate(call)
        return None
    return builder.bind(call)


def _emit(name, *args, version=1):
    acle(name, *args, result="void", version=version)


def lanes(bits=32):
    """Streaming vector length in elements of the given width."""
    if bits not in (8, 16, 32, 64):
        raise ValueError("Expected 8, 16, 32 or 64 bits")
    return acle({8: "svcntb", 16: "svcnth", 32: "svcntw", 64: "svcntd"}[bits], result="uint64")


def predicate(bits=32, *, count=None, group=1):
    """All lanes, or the first count lanes, of one vector or a vector group."""
    if bits not in (8, 16, 32, 64):
        raise ValueError("Expected 8, 16, 32 or 64 bits")
    if isinstance(count, int | tirx.IntImm) and int(count) < 0:
        raise ValueError("Predicate count must be nonnegative")
    # A negative dynamic remainder must produce an empty mask. Converting
    # it to unsigned would activate every lane and overrun a tail buffer.
    signed = isinstance(count, tirx.PrimExpr) and str(count.dtype).startswith("int")
    suffix = "s64" if signed else "u64"
    if group == 1:
        return acle(f"svptrue_b{bits}") if count is None else acle(f"svwhilelt_b{bits}_{suffix}", 0, count)
    _group(group)
    if count is None:
        return acle(f"svptrue_c{bits}", version=2)
    return acle(f"svwhilelt_c{bits}_{suffix}", 0, count, group, version=2)


def load(src, pg, group=1, *, streaming=False):
    """Load one vector or a group. Use streaming=True for a non-temporal hint."""
    op = "svldnt1" if streaming else "svld1"
    suffix = "" if group == 1 else f"_x{_group(group)}"
    return acle(f"{op}_{_type(src.dtype)}{suffix}", pg, access_ptr(src, "r"), version=1 if group == 1 else 2)


def store(dst, pg, value, group=1, *, streaming=False):
    suffix = "" if group == 1 else f"_x{_group(group)}"
    op = "svstnt1" if streaming else "svst1"
    _emit(f"{op}_{_type(dst.dtype)}{suffix}", pg, access_ptr(dst, "w"), value, version=1 if group == 1 else 2)


def prefetch(src, pg):
    """PLDL2KEEP hint for a vector of words."""
    _emit("svprfw", pg, access_ptr(src, "r"), 2)


def dup(value, dtype="float32"):
    return acle(f"svdup_n_{_type(dtype)}", value)


def dup4(a, b, c, d):
    """Replicate four FP32 coefficients in each 128-bit segment."""
    return acle("svdupq_n_f32", a, b, c, d)


def join(*vectors):
    return acle(f"svcreate{_group(len(vectors))}", *vectors)


def get(vectors, index, group=4):
    return acle(f"svget{_group(group)}", vectors, _imm(index, group, "vector index"))


def ext(a, b, offset):
    """Extract a shifted vector from the concatenation of a and b."""
    return acle("svext", a, b, _imm(offset, 256, "offset"))


def zero(mask=None):
    """Clear all ZA, or a mask of the eight ZA.D tiles."""
    if mask is None:
        _emit("svzero_za")
    else:
        _emit("svzero_mask_za", _imm(mask, 256, "mask"))


_PRODUCT_INPUTS = {16: ("f16", "bf16"), 32: ("f32", "f16", "bf16", "s8", "u8", "s16", "u16"), 64: ("f64", "s16", "u16")}


def _signedness(ty, mixed):
    if not mixed:
        return ""
    if ty not in ("s8", "u8", "s16", "u16"):
        raise ValueError("Mixed signedness requires integer vectors")
    return "su" if ty.startswith("s") else "us"


def mopa(tile, rows, cols, a, b, dtype="float32", *, subtract=False, mixed=False, acc_bits=None):
    """Predicated outer product, with an optional explicit accumulator width.

    dtype describes the left operand. Set mixed for opposite signedness.
    Halfword integer inputs can accumulate into ZA32 on SME2 or ZA64 with
    SME_I16I64. Narrow floating accumulators need the corresponding extension.
    """
    ty = _type(dtype)
    if acc_bits is None:
        acc_bits = 64 if ty in ("f64", "s16", "u16") else 32
    if ty not in _PRODUCT_INPUTS.get(acc_bits, ()):
        raise ValueError(f"Unsupported outer product input {dtype} for ZA{acc_bits}")
    half_to_word = acc_bits == 32 and ty in ("s16", "u16")
    if mixed and half_to_word:
        raise ValueError("Mixed halfword outer products need ZA64")
    op = "sv" + _signedness(ty, mixed) + ("mops" if subtract else "mopa")
    _emit(f"{op}_za{acc_bits}_{ty}_m", _imm(tile, acc_bits // 8, "tile"), rows, cols, a, b, version=2 if half_to_word else 1)


def bmopa(tile, rows, cols, a, b, dtype="uint32", *, subtract=False):
    """SME2 binary outer product of packed 32-bit words."""
    ty = _type(dtype)
    if ty not in ("s32", "u32"):
        raise ValueError("Binary outer products require packed 32-bit words")
    op = "svbmops" if subtract else "svbmopa"
    _emit(f"{op}_za32_{ty}_m", _imm(tile, 4, "tile"), rows, cols, a, b, version=2)


def _slice(vertical, tile, bits):
    if bits not in (8, 16, 32, 64, 128):
        raise ValueError("Invalid ZA tile element width")
    _imm(tile, bits // 8, "tile")
    return f"{'ver' if vertical else 'hor'}_za{bits}"


def load_slice(tile, index, pg, src, *, vertical=False):
    _emit(f"svld1_{_slice(vertical, tile, src.dtype.bits)}", tile, index, pg, access_ptr(src, "r"))


def store_slice(tile, index, pg, dst, *, vertical=False):
    _emit(f"svst1_{_slice(vertical, tile, dst.dtype.bits)}", tile, index, pg, access_ptr(dst, "w"))


def read(tile, index, *, vertical=False, group=4, dtype="float32"):
    suffix = _slice(vertical, tile, DataType(dtype).bits)
    return acle(f"svread_{suffix}_{_type(dtype)}_vg{_group(group)}", tile, index, version=2)


def write(tile, index, value, *, vertical=False, group=4, dtype="float32"):
    suffix = _slice(vertical, tile, DataType(dtype).bits)
    _emit(f"svwrite_{suffix}_{_type(dtype)}_vg{_group(group)}", tile, index, value, version=2)


def read_slice(tile, index, pg, inactive, *, vertical=False, dtype="float32"):
    """Read one predicated ZA slice, merging inactive lanes from a vector."""
    suffix = _slice(vertical, tile, DataType(dtype).bits)
    return acle(f"svread_{suffix}_{_type(dtype)}_m", inactive, pg, tile, index)


def write_slice(tile, index, pg, value, *, vertical=False, dtype="float32"):
    suffix = _slice(vertical, tile, DataType(dtype).bits)
    _emit(f"svwrite_{suffix}_{_type(dtype)}_m", tile, index, pg, value)


def load_array(index, src):
    """Load one whole streaming vector into the ZA array."""
    _emit("svldr_za", index, access_ptr(src, "r"))


def store_array(index, dst):
    _emit("svstr_za", index, access_ptr(dst, "w"))


def add_vector(tile, rows, cols, value, *, vertical=False, dtype="int32"):
    """Add a vector across the selected rows or columns of an integer tile."""
    ty = _type(dtype)
    if ty not in ("s32", "u32", "s64", "u64"):
        raise ValueError("ZA vector add requires 32-bit or 64-bit integers")
    bits = DataType(dtype).bits
    axis = "va" if vertical else "ha"
    _emit(f"svadd{axis}_za{bits}_{ty}_m", _imm(tile, bits // 8, "tile"), rows, cols, value)


def _group_suffix(group, dtype):
    bits = DataType(dtype).bits
    return f"za{bits}_{_type(dtype)}_vg1x{_group(group)}"


def read_group(index, group=4, dtype="float32"):
    return acle(f"svread_{_group_suffix(group, dtype)}", index, version=2)


def write_group(index, value, group=4, dtype="float32"):
    _emit(f"svwrite_{_group_suffix(group, dtype)}", index, value, version=2)


def add_group(index, value, group=4, dtype="float32", *, subtract=False):
    if _type(dtype) not in ("f16", "bf16", "f32", "s32", "u32", "f64", "s64", "u64"):
        raise ValueError("Unsupported ZA add/subtract accumulator")
    op = "svsub" if subtract else "svadd"
    _emit(f"{op}_{_group_suffix(group, dtype)}", index, value, version=2)


def add_write(index, vectors, other, *, dtype="int32", group=4, pairwise=False, subtract=False):
    """Overwrite a ZA group with the sum or difference of integer operands."""
    if _type(dtype) not in ("s32", "u32", "s64", "u64"):
        raise ValueError("ZA add-write needs 32-bit or 64-bit integers")
    op = "svsub_write" if subtract else "svadd_write"
    mode = "" if pairwise else "_single"
    _emit(f"{op}{mode}_{_group_suffix(group, dtype)}", index, vectors, other, version=2)


def _multiply(op, index, vectors, weight, dtype, group, lane, pairwise, acc_bits, *, dot_product=False):
    if pairwise and lane is not None:
        raise ValueError("Choose a vector group or an indexed lane as the second operand")
    mode = "" if pairwise else "_single" if lane is None else "_lane"
    bits = DataType(dtype).bits
    limit = 128 // (acc_bits if dot_product else bits)
    args = () if lane is None else (_imm(lane, limit, "lane"),)
    factor = 1 if dot_product else acc_bits // bits
    _emit(f"{op}{mode}_za{acc_bits}_{_type(dtype)}_vg{factor}x{_group(group)}", index, vectors, weight, *args, version=2)


def mla(index, vectors, weight, *, lane=None, group=4, subtract=False, dtype="float32", pairwise=False, mixed=False, acc_bits=None):
    """Accumulate a group times a vector, indexed lane or matching group."""
    ty = _type(dtype)
    if acc_bits is None:
        acc_bits = 64 if ty == "f64" else 32
    if ty not in _PRODUCT_INPUTS.get(acc_bits, ()):
        raise ValueError(f"Unsupported MLA input {dtype} for ZA{acc_bits}")
    if mixed and (subtract or ty not in ("s8", "u8")):
        raise ValueError("Mixed MLA requires byte inputs and addition")
    op = "sv" + _signedness(ty, mixed) + ("mls" if subtract else "mla")
    _multiply(op, index, vectors, weight, dtype, group, lane, pairwise, acc_bits)


def dot(index, vectors, weight, *, lane=None, group=4, dtype="int8", pairwise=False, mixed=False, acc_bits=32, vertical=False):
    """Accumulate grouped dot products. Vertical products require a lane."""
    ty = _type(dtype)
    supported = {32: ("f16", "bf16", "s8", "u8", "s16", "u16"), 64: ("s16", "u16")}
    if ty not in supported.get(acc_bits, ()) or (mixed and ty not in ("s8", "u8")):
        raise ValueError(f"Unsupported dot input {dtype} for ZA{acc_bits}")
    if vertical and (lane is None or group != acc_bits // DataType(dtype).bits):
        raise ValueError("Vertical dot needs an indexed lane and a group matching the widening factor")
    op = "sv" + _signedness(ty, mixed) + ("vdot" if vertical else "dot")
    _multiply(op, index, vectors, weight, dtype, group, lane, pairwise, acc_bits, dot_product=True)


def zero_zt():
    _emit("svzero_zt", 0, version=2)


def _table_pointer(base, mode):
    if base.dtype.bits not in (8, 16, 32, 64) or base.dtype.lanes != 1:
        raise ValueError("ZT0 storage must use scalar byte, halfword, word or doubleword elements")
    extent = 512 // base.dtype.bits
    # Check static offsets for the fixed-size, unpredicated ZT transfer.
    # Dynamic offsets need a bounds guarantee from the caller.
    if isinstance(base, tirx.BufferLoad) and not len(base.buffer.strides):
        offset, size = 0, 1
        for i, dim in zip(base.indices, base.buffer.shape):
            if not isinstance(i, tirx.IntImm) or not isinstance(dim, tirx.IntImm):
                break
            size *= int(dim)
            offset = offset * int(dim) + int(i)
        else:
            if offset < 0 or offset + extent > size:
                raise ValueError("ZT0 transfer needs 64 contiguous bytes from the specified offset")
    return access_ptr(base, mode, extent=extent)


def load_zt(src):
    """Load the 64-byte ZT0 lookup table."""
    _emit("svldr_zt", 0, _table_pointer(src, "r"), version=2)


def store_zt(dst):
    _emit("svstr_zt", 0, _table_pointer(dst, "w"), version=2)


def lookup(indices, lane, *, bits=4, dtype="float32", group=1):
    if bits not in (2, 4):
        raise ValueError("ZT0 lookup indices must be 2 or 4 bits")
    suffix = "" if group == 1 else f"_x{_group(group)}"
    if bits == 4 and group == 4 and _type(dtype) in ("s8", "u8"):
        # Two index vectors supply four result vectors. No lane selector.
        _imm(lane, 1, "lane")
        return acle(f"svluti4_zt_{_type(dtype)}_x4", 0, indices, version=2)
    limit = DataType(dtype).bits // (bits * group)
    if _type(dtype) not in ("s8", "u8", "s16", "u16", "f16", "bf16", "u32", "s32", "f32") or limit < 1:
        raise ValueError("Unsupported ZT0 element width or group")
    return acle(f"svluti{bits}_lane_zt_{_type(dtype)}{suffix}", 0, indices, _imm(lane, limit, "lane"), version=2)


class ZATile:
    """A typed view of one physical tile, with a scalable square shape.

    Views are aliases, including views of different element widths. Creating
    a view emits no code and never clears state. load and store take a 2D
    buffer element as the top left corner. Supply extents for partial tiles.
    """

    def __init__(self, index, dtype="float32"):
        self.dtype = _type(dtype)
        self.bits = DataType(dtype).bits
        self.index = _imm(index, self.bits // 8, "tile")

    def clear(self):
        """Clear exactly this tile, preserving the other tiles at this width."""
        zero(sum(1 << i for i in range(self.index, 8, self.bits // 8)))

    def _transfer(self, base, rows, cols, transpose, transfer):
        if not isinstance(base, tirx.BufferLoad) or len(base.indices) != 2:
            raise ValueError("A ZA tile transfer needs a 2D buffer element")
        if _type(base.dtype) != self.dtype:
            raise ValueError("Buffer and ZA tile dtypes must match")
        if len(base.buffer.strides) and not tirx.analysis.expr_deep_equal(
            base.buffer.strides[-1], tirx.const(1, base.buffer.strides[-1].dtype)
        ):
            raise ValueError("A ZA tile transfer requires a contiguous inner dimension")
        y, x = base.indices
        size = tirx.Cast("int32", lanes(self.bits))
        pg = predicate(self.bits, count=None if cols is None else tirx.max(0, cols))
        with builder.serial(size if rows is None else tirx.min(size, rows)) as i:
            transfer(self.index, i, pg, base.buffer[y + i, x], vertical=transpose)

    def load(self, src, rows=None, cols=None, *, transpose=False):
        """Load active rows, optionally writing them to vertical ZA slices."""
        self._transfer(src, rows, cols, transpose, load_slice)

    def store(self, dst, rows=None, cols=None, *, transpose=False):
        """Store active rows, optionally reading from vertical ZA slices."""
        self._transfer(dst, rows, cols, transpose, store_slice)

    def mopa(self, rows, cols, a, b, dtype="float32", *, subtract=False, mixed=False):
        """Accumulate into this view. Predicates refer to the input vectors."""
        ty = _type(dtype)
        if self.dtype in ("f16", "bf16") and ty != self.dtype:
            raise ValueError("Narrow floating accumulators require matching input types")
        if (self.dtype in ("f16", "bf16", "f32", "f64")) != (ty.startswith("f") or ty == "bf16"):
            raise ValueError("Outer product input and accumulator dtypes are incompatible")
        mopa(self.index, rows, cols, a, b, dtype, subtract=subtract, mixed=mixed, acc_bits=self.bits)
