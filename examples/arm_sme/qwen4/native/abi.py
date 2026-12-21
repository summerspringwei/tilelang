"""Small host shims for the C interface emitted by TileLang's SME backend."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import torch

_TYPES = {
    torch.int8: "int8_t*",
    torch.uint8: "uint8_t*",
    torch.uint16: "uint16_t*",
    torch.bfloat16: "__bf16*",
    torch.float32: "float*",
    torch.int32: "int32_t*",
    torch.int64: "int64_t*",
}


@lru_cache(None)
def signature(kernel):
    """Mirror the CPU wrapper's explicit arguments followed by dynamic extents."""
    a = kernel.adapter
    if kernel.execution_backend != "cython" or a.result_idx or not hasattr(a, "lib"):
        raise ValueError("Expected a Cython SME kernel with explicit output tensors")
    params = a.prim_func.params
    types = []
    for var, param in zip(params, a.params, strict=True):
        if var in a.prim_func.buffer_map:
            types.append(_TYPES[param.torch_dtype()])
        elif str(var.dtype) == "int32":
            types.append("int32_t")
        else:
            raise ValueError(f"Unsupported scalar type {var.dtype}")
    for var in a.dynamic_symbolic_map:
        if str(var.dtype) != "int32":
            raise ValueError("Only int32 dynamic dimensions supported")
        types.append("int32_t")
    return tuple(types)


def compile_host(source, flags=()):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "host.dylib"
        subprocess.run(
            ["clang++", "-x", "c++", "-std=c++17", "-O3", *flags, "-shared", "-o", str(path), "-"], input=source, text=True, check=True
        )
        return ctypes.CDLL(str(path))


@lru_cache(None)
def stubs(signatures):
    source = "#include <stdint.h>\n"
    for i, types in enumerate(signatures):
        source += f'extern "C" int32_t stub{i}({", ".join(types)}) {{ return 0; }}\n'
    module = compile_host(source)
    return {types: getattr(module, f"stub{i}") for i, types in enumerate(signatures)}
