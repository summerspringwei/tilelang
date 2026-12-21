"""Load the official Qwen4 FP8 text backbone without allocating vision or MTP weights."""

import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM

from .layers import Projection, RoutedExperts, install_dense, unpack_weight

BACKENDS = (
    "sme",
    "sme-expanded",
    "sme-mopa",
    "sme-mopa-expanded",
    "sme-fused",
    "sme-fused-expanded",
    "sme-native",
    "sme-native-expanded",
    "sme-mega",
    "sme-mega-expanded",
    "sme-mega-wide",
    "sme-mega-q4",
    "torch",
    "transformers",
)
DEFAULT_MODEL = Path.home() / "Models" / "Qwen4-35B-A3B-FP8"
PREFIX = "model.language_model."


class ShardedEmbedding(nn.Module):
    """Use the file-backed FP8 table directly and convert only the selected n-grams."""

    def __init__(self, shards, scale, shape):
        super().__init__()
        if not shards or any(w.dtype != torch.float8_e4m3fn or w.shape != shards[0].shape for w in shards):
            raise ValueError("Expected equally sized FP8 n-gram shards")
        self.rows, self.width = shards[0].shape
        if (self.rows * len(shards), self.width) != tuple(shape) or scale.shape != (1,) or scale.dtype != torch.bfloat16:
            raise ValueError("Unexpected n-gram dimensions or scale")
        # Transformers queries weight.device. Keep a zero-element CPU buffer for it.
        self.register_buffer("weight", torch.empty(0, dtype=torch.uint8), persistent=False)
        self.register_buffer("scale", scale)
        self.shards = [s.view(torch.uint8) for s in shards]

    def forward(self, indices):
        flat = indices.flatten()
        out = torch.empty((flat.numel(), self.width), dtype=torch.uint8)
        owner = flat // self.rows
        for i in owner.unique().tolist():
            if not 0 <= i < len(self.shards):
                raise IndexError("N-gram id out of range")
            pos = (owner == i).nonzero().flatten()
            out[pos] = self.shards[i].index_select(0, flat[pos] - i * self.rows)
        return out.view(torch.float8_e4m3fn).bfloat16().mul_(self.scale).view(*indices.shape, self.width)


class Weights:
    def __init__(self, root, stack):
        self.map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.root = root
        self.stack = stack
        self.files = {}
        for filename in set(self.map.values()):
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError("Invalid shard path")

    def __call__(self, key):
        filename = self.map[key]
        if filename not in self.files:
            self.files[filename] = self.stack.enter_context(safe_open(self.root / filename, framework="pt", device="cpu"))
        return self.files[filename].get_tensor(key)

    def experts(self, layer, config, down):
        """Join gate and up along N. All 256 experts keep separate scales."""
        e = config.num_experts
        d = config.moe_intermediate_size
        h = config.hidden_size
        n, k = (h, d) if down else (2 * d, h)
        names = ("down",) if down else ("gate", "up")
        offset = n // len(names)
        weights = torch.empty((e, n, k), dtype=torch.uint8)
        scales = torch.empty((e, n // 128, k // 128), dtype=torch.float32)
        for i in range(e):
            for j, name in enumerate(names):
                key = f"{PREFIX}layers.{layer}.mlp.experts.{i}.{name}_proj.weight"
                w = self(key)
                s = self(key + "_scale_inv")
                if (
                    w.shape != (offset, k)
                    or w.dtype != torch.float8_e4m3fn
                    or s.shape != (offset // 128, k // 128)
                    or s.dtype != torch.float32
                ):
                    raise ValueError(f"Unexpected FP8 weight or scale for {key}")
                weights[i, j * offset : (j + 1) * offset].copy_(w.view(torch.uint8))
                scales[i, j * offset // 128 : (j + 1) * offset // 128].copy_(s)
        return weights.view(torch.float8_e4m3fn), scales


def load_model(root=DEFAULT_MODEL, backend="sme", *, dense=True, recurrent=True, fast_decode=True):
    """Create a single-request CPU model. Backend 'torch' is the independent reference."""
    native = backend.startswith(("sme-native", "sme-mega"))
    fused = native or backend.startswith("sme-fused")
    if fused and not (dense and recurrent and fast_decode):
        raise ValueError("Fused execution requires the full set of TileLang operators")
    mopa = fused or backend.startswith("sme-mopa")
    if backend not in BACKENDS:
        raise ValueError("Unknown backend")
    if mopa:
        from .optimized import GroupedMLP, PanelExperts, install_panels
    root = Path(root)
    raw = json.loads((root / "config.json").read_text())
    quant = raw.get("quantization_config", {})
    if raw.get("model_type") != "qwen4_moe" or quant.get("quant_method") != "fp8" or quant.get("weight_block_size") != [128, 128]:
        raise ValueError("Use the Qwen/Qwen4-35B-A3B-FP8 checkpoint")
    config = AutoConfig.from_pretrained(root, local_files_only=True).text_config
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    if backend.startswith("sme"):
        from .kernels import require_sme

        require_sme()

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(config)
    # RoPE buffers are non-persistent, so create them directly on CPU.
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    with ExitStack() as stack:
        weights = Weights(root, stack)
        for path in set(weights.map.values()):
            if not (root / path).is_file():
                raise FileNotFoundError(f"Incomplete checkpoint, missing {path}")
        for i, block in enumerate(model.model.layers):
            if block.ple is not None:
                module = block.ple.ple_embedding
                base = f"{PREFIX}layers.{i}.ple.ple_embedding.ngram_embedding."
                shards = [weights(f"{base}shard_{j}.weight") for j in range(config.split_ngram_parts)]
                module.ngram_embedding = ShardedEmbedding(shards, weights(base + "weight_scale"), module.ngram_embedding.weight.shape)
            if not backend.startswith("sme"):
                for down in (False, True):
                    name = "down_proj" if down else "gate_up_proj"
                    expert = unpack_weight(*weights.experts(i, config, down))
                    setattr(block.mlp.experts, name, nn.Parameter(expert, requires_grad=False))
            elif mopa:
                compact = not backend.endswith("-expanded")
                block.mlp.experts = GroupedMLP(
                    PanelExperts(*weights.experts(i, config, False), compact, fast_decode=fast_decode),
                    PanelExperts(*weights.experts(i, config, True), compact, fast_decode=fast_decode),
                )
            else:

                def project(down, index=i):
                    return Projection(*weights.experts(index, config, down), config.num_experts_per_tok, not down, backend == "sme")

                block.mlp.experts = RoutedExperts(project(False), project(True))

        # The remaining meta tensors have a one-to-one mapping to checkpoint tensors.
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if not tensor.is_meta:
                continue
            key = name.replace("model.", PREFIX, 1)
            value = weights(key)
            if value.shape != tensor.shape or value.dtype != (torch.bfloat16 if tensor.is_floating_point() else tensor.dtype):
                raise ValueError(f"Unexpected tensor {key} {value.shape} {value.dtype}")
            parent, attr = name.rsplit(".", 1)
            if isinstance(tensor, nn.Parameter):
                value = nn.Parameter(value, requires_grad=False)
            setattr(model.get_submodule(parent), attr, value)

    if mopa and dense and recurrent:
        install_panels(model, fast_decode=fast_decode)
        if fast_decode and not fused:
            from .decode import install_short_attention

            install_short_attention(model)
    elif backend.startswith("sme") and dense:
        install_dense(model)
    if backend != "transformers" and recurrent:
        from .delta import install_delta

        install_delta(model, use_sme=backend.startswith("sme"), sequence=mopa, fast_decode=fast_decode)
    if fused:
        from .fused.model import FusedText

        model = FusedText(model).eval()
        if backend == "sme-mega-q4":
            from .quant.program import QuantProgram

            model.program = QuantProgram(model)
        elif backend.startswith("sme-mega"):
            from .mega.program import MegaProgram

            model.program = MegaProgram(model, wide=backend.endswith("-wide"))
        elif native:
            from .native.program import Program

            model.program = Program(model)
    return model.eval()


def tokenizer(root=DEFAULT_MODEL):
    # The checkpoint includes a compatible local tokenizer and chat template.
    return AutoTokenizer.from_pretrained(Path(root) / "tokenizer-compat", local_files_only=True, trust_remote_code=False)
