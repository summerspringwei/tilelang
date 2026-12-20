"""CPU causal convolution and TileLang recurrence for the Qwen4 text decoder."""

import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import l2norm


def causal_silu(history, weight, length, dilation=1):
    """Last length outputs of a depthwise causal convolution, [batch, channel, time]."""
    span = (weight.shape[-1] - 1) * dilation
    needed = length + span
    if history.shape[-1] < needed:
        history = F.pad(history, (needed - history.shape[-1], 0))
    if weight.ndim == 2:
        # [channels, taps] with contiguous channel vectors. Accumulate the
        # four products in FP32 without materializing a [B,C,T,4] tensor.
        rows = history[..., -needed:].transpose(1, 2).float()
        values = rows[:, :length] * weight[:, 0]
        for tap in range(1, weight.shape[1]):
            start = tap * dilation
            values.addcmul_(rows[:, start : start + length], weight[:, tap])
        return F.silu(values.to(history.dtype)).transpose(1, 2)
    windows = history[..., -needed:].unfold(-1, span + 1, 1)[..., ::dilation]
    values = (windows.float() * weight.float()).sum(-1)
    return F.silu(values.to(history.dtype))


def cached_conv(kernel, history, mixed, weight):
    """Update a contiguous [1,C,4] cache and return SiLU in model precision."""
    out = torch.empty(mixed.shape[-1], dtype=torch.float32)
    kernel(history[0].view(torch.uint16), mixed.view(-1).view(torch.uint16), weight.T, out)
    return F.silu(out.bfloat16()).view_as(mixed)


def ple_conv(self, hidden_states, cache, **kwargs):
    history = hidden_states.transpose(1, 2)
    if cache is not None:
        history = cache.update_conv_state(history, self.layer_idx, state_idx=1, conv_kernel_size=self.short_conv_state_len)
    return causal_silu(history, self.conv1d.weight, hidden_states.shape[1], self.conv1d.dilation[0]).transpose(1, 2)


class DeltaDecode(nn.Module):
    """Prefill or advance a single unpadded request. Use Transformers for other inputs."""

    def __init__(self, layer, use_sme=True, sequence=False, fast_decode=False):
        super().__init__()
        self.layer = layer
        self.heads = layer.num_v_heads
        self.dim = layer.head_v_dim
        self.kheads = layer.num_k_heads
        if layer.head_k_dim != self.dim or self.heads % self.kheads or layer.activation != "silu":
            raise ValueError("Unsupported Qwen4 linear attention configuration")
        self.kernel = None
        self.sequence = None
        if use_sme:
            from .kernels import gated_delta

            self.kernel = gated_delta(self.heads, self.dim, self.heads // self.kheads)
            if sequence:
                self.workers = 4 if self.heads % 4 == 0 else 1
                self.sequence = gated_delta(self.heads, self.dim, self.heads // self.kheads, self.workers)
        self.register_buffer("decay_weight", -layer.A_log.float().exp(), persistent=False)
        weight = layer.conv1d.weight.float()
        if sequence:
            weight = weight[:, 0].T.contiguous().T
        self.register_buffer("conv_weight", weight, persistent=False)
        self.conv_step = None
        if fast_decode and sequence and layer.conv_kernel_size == 4 and weight.shape[0] % 32 == 0:
            from .decode import conv_step

            self.conv_step = conv_step(weight.shape[0])

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        layer = self.layer
        i = layer.layer_idx
        state = cache.get_recurrent_state(i) if cache is not None else None
        if (
            hidden_states.shape[0] != 1
            or attention_mask is not None
            or cache is None
            or (state is not None and state.dtype != torch.float32)
            or cache.is_recording_past(i)
        ):
            return layer(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

        length = hidden_states.shape[1]
        if hasattr(layer, "in_proj_qkvz"):
            mixed, z = layer.in_proj_qkvz(hidden_states).split((2 * layer.key_dim + layer.value_dim, layer.value_dim), dim=-1)
            a, b = layer.in_proj_ab(hidden_states).chunk(2, dim=-1)
        else:
            mixed = layer.in_proj_qkv(hidden_states)
            z = layer.in_proj_z(hidden_states)
            a, b = layer.in_proj_a(hidden_states), layer.in_proj_b(hidden_states)
        # Only use the in-place path on an initialized, ordinary Transformers
        # linear cache. Prefill and custom cache types keep the public update.
        from transformers.cache_utils import LinearAttentionLayer

        cached = None
        if self.conv_step is not None and length == 1 and state is not None and mixed.dtype == torch.bfloat16:
            entry = cache.layers[i] if hasattr(cache, "layers") else None
            if type(entry) is LinearAttentionLayer and entry.has_previous_state[0]:
                cached = entry.conv_states[0]
        if cached is not None and cached.shape == (1, mixed.shape[-1], 4) and cached.is_contiguous() and cached.dtype == mixed.dtype:
            conv = cached_conv(self.conv_step, cached, mixed, self.conv_weight)
            entry.cumulative_length_linear.add_(1)
        else:
            history = cache.update_conv_state(mixed.transpose(1, 2), i, conv_kernel_size=layer.conv_kernel_size)
            conv = causal_silu(history, self.conv_weight, length).transpose(1, 2)
        q, k, v = conv.split((layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
        q = q.reshape(1, length, self.kheads, self.dim)
        k = k.reshape(1, length, self.kheads, self.dim)
        v = v.reshape(1, length, self.heads, self.dim)
        decay = self.decay_weight * F.softplus(a.float() + layer.dt_bias)
        beta = b.sigmoid()
        if self.kernel is not None:
            q = l2norm(q[0].float().contiguous()) / math.sqrt(self.dim)
            k = l2norm(k[0].float().contiguous())
            v = v[0].float().contiguous()
            decay = decay[0].exp().contiguous()
            beta = beta[0].float().contiguous()
            out = torch.empty_like(v)
            current = torch.zeros((self.heads, self.dim, self.dim), dtype=torch.float32) if state is None else state[0].contiguous()
            if self.sequence is not None and length > 1:
                self.sequence(
                    q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), decay.flatten(), beta.flatten(), current, out, self.workers
                )
            else:
                for t in range(length):
                    self.kernel(q[t], k[t], v[t], decay[t], beta[t], current, out[t])
            final = current.unsqueeze(0)
        else:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_recurrent_gated_delta_rule

            out, final = torch_recurrent_gated_delta_rule(
                q, k, v, decay, beta, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True
            )
        cache.update_recurrent_state(final, i)
        z = z.reshape(-1, self.dim)
        values = layer.norm(out.reshape(-1, self.dim).to(z.dtype), z)
        return layer.out_proj(values.view(1, length, -1))


def install_delta(model, use_sme=True, sequence=False, fast_decode=False):
    for block in model.model.layers:
        if block.layer_type == "linear_attention":
            block.linear_attn = DeltaDecode(block.linear_attn, use_sme, sequence, fast_decode)
        if block.ple is not None:
            block.ple._short_conv = MethodType(ple_conv, block.ple)
