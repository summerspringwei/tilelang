"""Repack the existing prefill panels once, without modifying them."""

import torch

# Non-uniform signed INT8 levels indexed by a nibble. ZT0 byte lookups
# address the first byte of each 32-bit entry.
LEVELS = (-127, -94, -72, -54, -38, -24, -12, 0, 11, 21, 33, 46, 60, 77, 98, 127)


def table():
    return torch.tensor(LEVELS, dtype=torch.int8).repeat_interleave(4)


def encode(x, bits):
    step = x.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-20).div_(127)
    if bits == 8:
        return (x / step).round_().to(torch.int8), step.squeeze(-1)
    levels = torch.tensor(LEVELS, dtype=torch.float32)
    nearest = (torch.arange(-127, 128)[:, None] - levels).abs().argmin(1).byte()
    q = nearest[(x / step).round_().add_(127).long()]
    values = levels[q.long()]
    # Least-squares fit for the chosen codes.
    step = (values * x).sum(-1) / values.square_().sum(-1).clamp_min_(1)
    return q, step


def pack(panels, block=128, bits=4, fp8_scales=None):
    """Input is a BF16 dense panel or an interleaved E4M3 expert panel."""
    if not panels.is_contiguous() or panels.device.type != "cpu":
        raise ValueError("Expected contiguous CPU panels")
    if fp8_scales is None:
        if panels.ndim != 3 or panels.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 dense panels")
        panels = panels.unsqueeze(0)
    elif panels.ndim != 4 or panels.dtype != torch.int8 or fp8_scales.dtype != torch.float32:
        raise ValueError("Expected interleaved expert codes and FP32 scales")
    e, g, half, width = panels.shape
    k = half * 2
    if min(e, g, k) < 1 or width != 128 or bits not in (4, 8) or block < 16 or block % 16 or k % block:
        raise ValueError("Incompatible panel or quantization group")
    if fp8_scales is not None and (128 % block or tuple(fp8_scales.shape) != (e, g // 2, k // 128) or g % 2):
        raise ValueError("Expected 128 by 128 FP8 weight scales")
    w = torch.empty(e * g, k // 4, bits * 32, dtype=torch.uint8 if bits == 4 else torch.int8)
    s = torch.empty(e * g, k // block, 64, dtype=torch.float32)
    src = panels.view(e * g, half, 128)
    # Bound temporary FP32 and indexing storage even for the vocabulary head.
    chunk = max(1, (4 * 1024 * 1024) // (64 * k))
    if fp8_scales is not None:
        multipliers = fp8_scales.repeat_interleave(2, 1).repeat_interleave(128 // block, 2).reshape(e * g, k // block, 1)
    for start in range(0, e * g, chunk):
        raw = src[start : start + chunk]
        size = raw.shape[0]
        if fp8_scales is None:
            x = raw.view(size, half, 64, 2).transpose(1, 2)
        else:
            # Invert the SSHLLB/T interleave in mopa.pack_experts.
            x = raw.view(size, half, 2, 16, 2, 2).view(torch.float8_e4m3fn).permute(0, 2, 5, 3, 1, 4)
        x = x.reshape(size, 64, k // block, block).float()
        codes, scales = encode(x, bits)
        sc = scales.transpose(1, 2)
        if fp8_scales is not None:
            sc = sc * multipliers[start : start + size]
        s[start : start + size].copy_(sc)
        if bits == 4:
            # The even K coordinate occupies the low nibble, so LUTI4
            # produces four adjacent K values for each SDOT lane.
            codes = codes[..., ::2] | (codes[..., 1::2] << 4)
        w[start : start + size].view(size, k // 4, 64, bits // 2).copy_(codes.reshape(size, 64, k // 4, bits // 2).transpose(1, 2))
    return w.view(e, g, k // 4, bits * 32), s.view(e, g, k // block, 64)
