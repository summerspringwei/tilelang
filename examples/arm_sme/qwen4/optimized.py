"""Qwen4 modules with shared packed panels for prompt MOPA and cached DOT."""

import torch
from torch import nn
from torch.nn import functional as F

from .native.capture import launch
from .layers import unpack_weight
from .mopa import pack_experts, pack_panel, panel, routed_kernel, transpose_pairs


def prepare(x, k):
    """Use ZA to transpose the matrix without an explicit padded copy."""
    if x.dtype not in (torch.float16, torch.bfloat16) or x.shape[-1] != k:
        raise ValueError("Expected full rows of halfword activations")
    m = x.numel() // k
    words = torch.empty(((m + 15) // 16, k // 2, 16), dtype=torch.int32)
    transpose_pairs(k)(x.reshape(m, k).contiguous().view(torch.int32), words)
    return words.view(x.dtype)


class PanelLinear(nn.Module):
    def __init__(self, linear, *, fast_decode=False):
        super().__init__()
        self.n, self.k = linear.weight.shape
        self.register_buffer("packed", pack_panel(linear.weight, 64))
        self.workers = 4 if self.n * self.k >= 4096 * 2048 and self.n % 256 == 0 else 1
        self.prompt = panel(self.n, self.k, self.workers)
        self.single = None
        self.linear = None
        self.decode_workers = 1
        if fast_decode and self.n * self.k >= 4096 * 2048 and self.n % 512 == 0:
            self.decode_workers = 4 if self.n >= 65536 else 2
            self.single = panel(self.n, self.k, self.decode_workers, decode=True)
        elif (self.n, self.k) in ((256, 8192), (8192, 256), (512, 2048), (2048, 512), (1024, 2048)):
            self.single = panel(self.n, self.k, decode=True)
        else:
            self.linear = linear

    def forward(self, x):
        m = x.numel() // self.k
        shape = (*x.shape[:-1], self.n)
        if m == 1:
            if self.linear is not None:
                return self.linear(x)
            y = torch.empty((1, self.n), dtype=torch.bfloat16)
            launch("dense", self.single, x.reshape(1, self.k).contiguous(), self.packed, y, self.decode_workers)
        else:
            a = prepare(x, self.k)
            y = torch.empty((a.shape[0] * 16, self.n), dtype=torch.bfloat16)
            self.prompt(a, self.packed, y, self.workers)
        return y[:m].view(shape)


def merge(*layers):
    if any(l.bias is not None or l.in_features != layers[0].in_features for l in layers):
        raise ValueError("Fusion requires bias-free projections of the same input")
    weight = torch.cat([l.weight for l in layers])
    combined = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta", dtype=weight.dtype)
    combined.weight = nn.Parameter(weight, requires_grad=False)
    return combined


class SharedMLP(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.gate_up = merge(mlp.gate_proj, mlp.up_proj)
        self.down_proj = mlp.down_proj
        self.act_fn = mlp.act_fn

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)


def install_panels(model, *, fast_decode=False):
    for layer in model.model.layers:
        layer.mlp.shared_expert = SharedMLP(layer.mlp.shared_expert)
        if layer.layer_type == "linear_attention":
            attn = layer.linear_attn
            attn.in_proj_qkvz = merge(attn.in_proj_qkv, attn.in_proj_z)
            attn.in_proj_ab = merge(attn.in_proj_a, attn.in_proj_b)

    names = [
        name
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear)
        and not name.endswith((".in_proj_qkv", ".in_proj_z"))
        and m.bias is None
        and (name != "lm_head" or fast_decode)
        and m.in_features % 128 == 0
        and m.out_features % 64 == 0
        and m.weight.numel() >= 512 * 1024
        and m.weight.dtype == torch.bfloat16
    ]
    for name in names:
        model.set_submodule(name, PanelLinear(model.get_submodule(name), fast_decode=fast_decode))


def group_routes(ids):
    """Assign each router slot a unique position in a same-expert 16-row panel."""
    values, slots = ids.flatten().sort()
    unique, counts = values.unique_consecutive(return_counts=True)
    # Map sorted slot positions to their original locations after row padding.
    offsets = (counts + 15) // 16
    panels = offsets.sum().item()
    start = (offsets.cumsum(0) - offsets) * 16
    padding = start - (counts.cumsum(0) - counts)
    rank = torch.arange(slots.numel()) + padding.repeat_interleave(counts, output_size=slots.numel())
    inverse = torch.empty_like(slots)
    inverse[slots] = rank
    gather = torch.zeros(panels * 16, dtype=torch.long)
    gather[rank] = slots // ids.shape[1]
    expert = unique.repeat_interleave(offsets, output_size=panels).int().contiguous()
    return gather, inverse, expert


class PanelExperts(nn.Module):
    def __init__(self, codes, scales, compact, *, fast_decode=False):
        super().__init__()
        self.experts, self.n, self.k = codes.shape
        self.compact = compact
        self.register_buffer("weight", pack_experts(codes.view(torch.int8) if compact else unpack_weight(codes, scales)))
        self.register_buffer("scales", scales if compact else torch.zeros(1))
        self.workers = 4
        self.prompt = routed_kernel(self.experts, self.n, self.k, compact, self.workers, True)
        self.decode_workers = 2 if fast_decode else 1
        if fast_decode and compact:
            from .decode import expert_gemv

            self.single = expert_gemv(self.experts, self.n, self.k, self.decode_workers, lookahead=16)
        else:
            self.single = routed_kernel(self.experts, self.n, self.k, compact, self.decode_workers, False)

    def forward(self, x, ids, prompt):
        blocks = ids.numel()
        if x.shape != (blocks * (16 if prompt else 1), self.k):
            raise ValueError("Mismatched activation and route count")
        if self.compact and x.dtype != torch.float16:
            x = x.half()
        if prompt:
            x = prepare(x, self.k).view(blocks, -1)
        if self.compact:
            x = x.view(torch.uint16)
        y = torch.empty((blocks * (16 if prompt else 1), self.n), dtype=torch.float32 if self.compact else torch.bfloat16)
        kernel = self.prompt if prompt else self.single
        launch("expert", kernel, x.contiguous(), self.weight, self.scales, ids, y, self.workers if prompt else self.decode_workers)
        return y


class GroupedMLP(nn.Module):
    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up, self.down = gate_up, down

    def forward(self, hidden_states, top_k_index, top_k_weights):
        ids = top_k_index.int().contiguous()
        prompt = ids.shape[0] >= 8
        if prompt:
            gather, inverse, experts = group_routes(ids)
            x = hidden_states.index_select(0, gather)
        else:
            experts = ids.flatten()
            x = hidden_states.repeat_interleave(ids.shape[1], dim=0)
        gate, up = self.gate_up(x, experts, prompt).bfloat16().chunk(2, dim=-1)
        values = self.down(F.silu(gate) * up, experts, prompt)
        if prompt:
            values = values.index_select(0, inverse)
        return (values.bfloat16().view(*ids.shape, -1) * top_k_weights.unsqueeze(-1)).sum(1)
