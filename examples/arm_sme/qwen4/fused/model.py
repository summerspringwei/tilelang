"""Inference-only Qwen4 text executor with a fresh cache per request."""

from dataclasses import dataclass, field
from functools import lru_cache

from ..native.capture import launch
from types import SimpleNamespace

import torch
import tilelang
from tilelang.arm_sme import language as T

from ..mopa import panel
from ..optimized import PanelLinear
from .attention import angles, full_attention
from .embedding import embed, ple
from .linear import linear_attention
from .moe import mlp
from .pointwise import inject, mix, project, words


@dataclass
class State:
    layers: list[dict]
    position: int = 0
    lexical: dict = field(default_factory=dict)


@lru_cache(None)
def argmax(vocab):
    @T.prim_func
    def main(X: T.Tensor((vocab,), T.uint16), Y: T.Tensor((1,), T.int32)):
        with T.Kernel(1):
            best = T.alloc_local((1,), T.int32)
            best[0] = -65536
            Y[0] = 0
            for i in T.serial(vocab):
                bits = T.cast(X[i], "int32")
                key = T.if_then_else(bits >= 32768, 32768 - bits, bits)
                if key > best[0]:
                    best[0] = key
                    Y[0] = i

    return tilelang.compile(main, target="sme2")


def finish_packing(model):
    """Share prompt panels with single-row DOT and pack the smaller projections."""
    for layer in model.model.layers:
        router = layer.mlp.gate
        if not router.norm_topk_prob:
            raise ValueError("Expected normalized routing weights")
        if router.weight.shape[0] % 64 == 0:
            gate = PanelLinear(router, fast_decode=True)
            gate.top_k = router.top_k
            layer.mlp.gate = gate
        if layer.ple is not None:
            ple_layer = layer.ple
            table = ple_layer.ple_embedding.ngram_embedding
            codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
            table.register_buffer("lut", (codes.bfloat16() * table.scale).view(torch.uint16))
            ple_layer.register_buffer("taps", ple_layer.conv1d.weight[:, 0].float().T.contiguous())
        if layer.layer_type == "linear_attention":
            module = layer.linear_attn
            module.register_buffer("bias32", module.layer.dt_bias.float())
    # The two separate QKV and Z projections and the old A/B pair are
    # retained for Transformers compatibility. Only the merged pair runs.
    for name, mod in list(model.named_modules()):
        if isinstance(mod, PanelLinear):
            if mod.linear is not None:
                mod.single = panel(mod.n, mod.k, decode=True)
                mod.linear = None
        elif (
            isinstance(mod, torch.nn.Linear)
            and not name.endswith((".linear", ".in_proj_qkv", ".in_proj_z", ".in_proj_a", ".in_proj_b"))
            and mod.bias is None
            and mod.in_features % 128 == 0
            and mod.out_features % 64 == 0
        ):
            replacement = PanelLinear(mod, fast_decode=True)
            if replacement.linear is not None:
                replacement.single = panel(replacement.n, replacement.k, decode=True)
                replacement.linear = None
            model.set_submodule(name, replacement)


class FusedText(torch.nn.Module):
    """Batch one, contiguous text only. PyTorch owns storage and cache concatenation."""

    def __init__(self, model):
        super().__init__()
        self.config = c = model.config
        if (
            c.hidden_size % 64
            or c.ngram_size != 3
            or c.indexer_kv_heads != 1
            or c.indexer_head_dim != 128
            or c.linear_conv_kernel_dim != 4
            or c.ple_conv_kernel_size != 4
            or c.head_dim != 256
            or c.rope_parameters["rope_type"] != "default"
            or c.linear_key_head_dim % 64
            or c.indexer_budget < c.indexer_compress_ratio
        ):
            raise ValueError("Unsupported Qwen4 text configuration")
        finish_packing(model)
        self.layers = model.model.layers
        self.embedding = model.model.embed_tokens
        self.register_buffer("frequencies", model.model.rotary_emb.inv_freq)
        self.mixer = model.model.hyper_connection_mixer
        self.head = model.lm_head
        self.best = argmax(c.vocab_size)

    def select_token(self, logits):
        token = torch.empty(1, dtype=torch.int32)
        self.best(words(logits), token)
        return int(token[0])

    def forward(self, input_ids, cache=None, use_cache=True, logits_to_keep=1):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.numel() or logits_to_keep != 1 or not use_cache:
            raise ValueError("Use a single nonempty text request and one output position")
        ids = input_ids.reshape(-1).contiguous()
        m = len(ids)
        if cache is None:
            cache = State([{} for _ in self.layers])
        offset = cache.position
        c = self.config
        if offset + m > c.max_position_embeddings:
            raise ValueError("Request exceeds the model context limit")
        x = torch.empty(m, c.hc_count, c.hidden_size, dtype=torch.bfloat16)
        launch("embed", embed(c.vocab_size, c.hc_count, c.hidden_size), ids, words(self.embedding.weight), words(x))
        x = x.flatten(1)
        half = self.frequencies.numel()
        cs = torch.empty(m, 2, half, dtype=torch.bfloat16)
        launch("angles", angles(half), self.frequencies, cs, offset)
        for layer, state in zip(self.layers, cache.layers, strict=True):
            if layer.ple is not None:
                x = ple(layer.ple, x, ids, cache.lexical.setdefault(layer.ple.layer_idx, {}), offset)
            mixed, g = mix(layer.attn_hyper_connection, x)
            if layer.layer_type == "linear_attention":
                y = linear_attention(layer.linear_attn, mixed, state, offset)
            else:
                y = full_attention(layer.self_attn, mixed, cs, state, offset)
            x = inject(x, y, g)
            mixed, g = mix(layer.mlp_hyper_connection, x)
            x = inject(x, mlp(layer.mlp, mixed), g)
        cache.position += m
        last, _ = mix(self.mixer, x[-1:])
        return SimpleNamespace(logits=project(self.head, last).unsqueeze(0), cache=cache)
