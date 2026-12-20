"""Separate CPU ATen diagnostic pass. TileLang launches are outside ATen."""

from time import perf_counter_ns

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def primitive_work(op, args, result):
    """Count logical arithmetic. Leave movement and non-floating operations unscored."""
    if not isinstance(result, torch.Tensor) or not result.is_floating_point():
        return 0
    size = result.numel()
    if op == "scatter_add_":
        return args[2].numel()
    if op == "softplus":
        return 3 * size
    if op in ("mm", "bmm", "matmul", "linear"):
        return 2 * size * args[0].shape[-1]
    if op in ("mul", "mul_", "div", "div_", "add", "add_", "sub", "rsub", "sqrt", "rsqrt", "neg", "exp", "cos", "sin", "pow"):
        return size
    if op in ("sum", "mean"):
        return args[0].numel() - (size if op == "sum" else 0)
    if op in ("softmax", "_softmax", "_safe_softmax"):
        length = args[0].shape[args[1]]
        return 4 * size - size // max(length, 1)
    if op == "sigmoid":
        return 4 * size
    if op == "silu":
        return 5 * size
    return 0


class PrimitiveProfile(TorchDispatchMode):
    """Measure below Python modules. This sweep never contributes to operator times."""

    def __init__(self, trace):
        super().__init__()
        self.trace = trace

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        start = perf_counter_ns()
        output = func(*args, **kwargs)
        elapsed = perf_counter_ns() - start
        if self.trace.phase is not None:
            name = func._schema.name.removeprefix("aten::")
            work = primitive_work(name, args, output)
            dtype = str(output.dtype).removeprefix("torch.") if isinstance(output, torch.Tensor) else "other"
            traffic = (sum(x.nbytes for x in args if isinstance(x, torch.Tensor)) + output.nbytes) if work else 0
            self.trace.add((str(func), "ATen", dtype), elapsed, work, traffic)
        return output
