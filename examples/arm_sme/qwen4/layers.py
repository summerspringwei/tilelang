"""Model-local replacements for routed experts and dense decode projections."""

import torch
from torch import nn
from torch.nn import functional as F


def unpack_weight(codes, scales):
    """Dequantize E4M3FN using the checkpoint's per-128x128 multipliers."""
    e, n, k = codes.shape
    if codes.dtype != torch.float8_e4m3fn or scales.shape != (e, n // 128, k // 128) or scales.dtype != torch.float32:
        raise ValueError("Invalid expert quantization metadata")
    expanded = codes.float().view(e, n // 128, 128, k // 128, 128)
    return expanded.mul_(scales[:, :, None, :, None]).view(e, n, k).bfloat16()


class Projection(nn.Module):
    """Inputs are either shared by routes (gate/up) or separate per route (down)."""

    def __init__(self, codes, scales, routes, shared, compressed):
        super().__init__()
        from .kernels import pack_bf16, pack_fp8, projection

        self.experts, self.n, self.k = codes.shape
        self.routes = routes
        self.shared = shared
        self.kernel = projection(self.experts, self.n, self.k, routes, shared, compressed)
        if compressed:
            self.register_buffer("weight", pack_fp8(codes))
            self.register_buffer("scales", scales.contiguous())
        else:
            self.register_buffer("weight", pack_bf16(unpack_weight(codes, scales)))
            self.scales = None

    def forward(self, x, ids):
        tokens = ids.shape[0]
        rows = tokens * self.routes
        if ids.shape != (tokens, self.routes) or x.shape != (tokens if self.shared else rows, self.k):
            raise ValueError("Mismatched expert routing and activation shapes")
        y = torch.empty((rows, self.n), dtype=torch.float32)
        if self.scales is None:
            self.kernel(x.contiguous(), self.weight, ids, y)
        else:
            # Bitcast for the TileLang CPU ABI. The ACLE kernel reinterprets the bits.
            self.kernel(x.half().contiguous().view(torch.uint16), self.weight, self.scales, ids, y)
        return y.bfloat16()

    def grouped(self, x, ids, rows):
        from .kernels import projection

        if ids.shape != (x.shape[0] // rows, 1) or x.shape != (ids.numel() * rows, self.k):
            raise ValueError("Each group must have exactly one expert id")
        kernel = projection(self.experts, self.n, self.k, 1, False, True, rows)
        y = torch.empty((x.shape[0], self.n), dtype=torch.float32)
        kernel(x.half().contiguous().view(torch.uint16), self.weight, self.scales, ids, y)
        return y.bfloat16()


def route_groups(ids, experts):
    """Partition flattened top-k slots into disjoint groups sharing one expert."""
    sorted_ids, slots = ids.flatten().sort()
    counts = torch.bincount(sorted_ids, minlength=experts)
    ends = counts.cumsum(0)
    rank = torch.arange(slots.numel()) - (ends - counts)[sorted_ids.long()]
    sizes = counts[sorted_ids.long()]
    for rows in (4, 2, 1):
        used = sizes // rows * rows
        selected = (rank >= 0) & (rank < used)
        if selected.any():
            yield rows, slots[selected], sorted_ids[selected][::rows].reshape(-1, 1).contiguous()
        rank = rank - used
        sizes = sizes - used


class RoutedExperts(nn.Module):
    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up = gate_up
        self.down = down

    def forward(self, hidden_states, top_k_index, top_k_weights):
        ids = top_k_index.to(torch.int32).contiguous()
        if self.gate_up.scales is not None and ids.shape[0] >= 8:
            # Each FP8 conversion now supplies up to four independent tokens.
            values = hidden_states.new_empty((ids.numel(), hidden_states.shape[-1]))
            for rows, slots, expert in route_groups(ids, self.gate_up.experts):
                x = hidden_states.index_select(0, slots // ids.shape[1])
                gate, up = self.gate_up.grouped(x, expert, rows).chunk(2, dim=-1)
                projected = self.down.grouped(F.silu(gate) * up, expert, rows)
                values.index_copy_(0, slots, projected)
        else:
            gate, up = self.gate_up(hidden_states, ids).chunk(2, dim=-1)
            values = self.down(F.silu(gate) * up, ids)
        return (values.view(*ids.shape, -1) * top_k_weights.unsqueeze(-1)).sum(1)


class DenseDecode(nn.Module):
    """Keep Torch GEMM for prompt matrices. Use SME2 for a single row."""

    def __init__(self, layer):
        super().__init__()
        from .kernels import pack_bf16, projection

        self.linear = layer
        self.n, self.k = layer.weight.shape
        self.kernel = projection(1, self.n, self.k, 1, True, False)
        self.register_buffer("packed", pack_bf16(layer.weight.unsqueeze(0)))
        self.register_buffer("ids", torch.zeros((1, 1), dtype=torch.int32))

    def forward(self, x):
        if x.numel() != self.k:
            return self.linear(x)
        y = torch.empty((1, self.n), dtype=torch.float32)
        self.kernel(x.reshape(1, self.k).contiguous(), self.packed, self.ids, y)
        return y.bfloat16().view(*x.shape[:-1], self.n)


def install_dense(model):
    # These small shared-expert and hyper-connection GEMVs benefit from
    # grouped BF16 dot on M4 Max. Larger projections stay with PyTorch.
    shapes = {(256, 8192), (8192, 256), (512, 2048), (2048, 512)}
    names = [
        (name, layer)
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear)
        and layer.bias is None
        and layer.weight.dtype == torch.bfloat16
        and (layer.out_features, layer.in_features) in shapes
    ]
    for name, layer in names:
        model.set_submodule(name, DenseDecode(layer))
    return len(names)
