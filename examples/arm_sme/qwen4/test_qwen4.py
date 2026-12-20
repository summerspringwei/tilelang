"""Tests run without downloading any model. Native kernels need a 512-bit SME2 host."""

import json

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_moe")
from safetensors.torch import save_file
from transformers import AutoConfig, Qwen4MoeForCausalLM

from tilelang.testing import requires_sme
from .checkpoint import ShardedEmbedding, load_model
from .delta import causal_silu
from .kernels import gated_delta, pack_fp8, projection, require_sme
from .layers import route_groups


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(4)
        torch.manual_seed(17)
        yield
    torch.set_num_threads(previous)


def test_sharded_lookup():
    codes = torch.arange(32).view(8, 4).float().to(torch.float8_e4m3fn)
    scale = torch.tensor([0.5], dtype=torch.bfloat16)
    lookup = ShardedEmbedding(list(codes.chunk(4)), scale, codes.shape)
    idx = torch.tensor([[[0, 7, 3, 2, 7]]])
    torch.testing.assert_close(lookup(idx), codes.bfloat16()[idx] * scale)
    for i in [-1, 8]:
        with pytest.raises(IndexError):
            lookup(torch.tensor([i]))


def test_route_permutation():
    ids = torch.tensor([[3, 2, 0], [3, 2, 1], [3, 1, 0], [3, 1, 2], [3, 1, 0], [3, 2, 1], [3, 0, 2]], dtype=torch.int32)
    slots = []
    for count, index, experts in route_groups(ids, 4):
        slots.append(index)
        torch.testing.assert_close(ids.flatten()[index].view(-1, count), experts.expand(-1, count))
    torch.testing.assert_close(torch.cat(slots).sort().values, torch.arange(ids.numel()))


@pytest.mark.parametrize("length,dilation", [(1, 1), (2, 3), (19, 1), (17, 3)])
def test_causal_conv(length, dilation):
    x = torch.randn(1, 8, length).bfloat16()
    w = torch.randn(8, 1, 4).bfloat16()
    ref = torch.nn.functional.conv1d(x, w, groups=8, padding=3 * dilation, dilation=dilation)
    expected = torch.nn.functional.silu(ref[..., :length])
    torch.testing.assert_close(causal_silu(x, w, length, dilation), expected)
    torch.testing.assert_close(causal_silu(x, w, 1, dilation), expected[..., -1:])


@requires_sme(2)
def test_fp8_finite_alphabet():
    """Identity activations check every finite E4M3FN bit pattern, including both signs."""
    require_sme()
    bits = torch.arange(256, dtype=torch.uint8)
    bits[127] = bits[255] = 0
    codes = bits.view(torch.float8_e4m3fn).view(1, 256, 1).expand(1, 256, 128).contiguous()
    acts = torch.eye(128, dtype=torch.float16)
    ids = torch.zeros((128, 1), dtype=torch.int32)
    y = torch.empty(128, 256)
    kernel = projection(1, 256, 128, 1, True, True)
    kernel(acts.view(torch.uint16), pack_fp8(codes), torch.ones(1, 2, 1), ids, y)
    torch.testing.assert_close(y, codes[0].float().T, atol=0, rtol=0)


@requires_sme(2)
@pytest.mark.parametrize("rows", [1, 2, 4])
def test_scaled_projection(rows):
    codes = (torch.randn(3, 256, 512) * 50).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.rand(3, 2, 4) * 0.01
    weight = codes.float() * scales.repeat_interleave(128, 1).repeat_interleave(128, 2)
    x = torch.randn(3 * rows, 512).half()
    ids = torch.tensor([[2], [1], [2]], dtype=torch.int32)
    out = torch.empty(3 * rows, 256)
    kernel = projection(3, 256, 512, 1, False, True, rows)
    kernel(x.view(torch.uint16), pack_fp8(codes), scales, ids, out)
    ref = torch.cat([a.float() @ weight[i].T for a, i in zip(x.split(rows), [2, 1, 2], strict=True)])
    torch.testing.assert_close(out, ref, atol=2e-4, rtol=1e-4)


@requires_sme(2)
def test_gated_delta():
    kernel = gated_delta(4, 128, 2)
    state = torch.randn(4, 128, 128)
    expected = state.clone()
    out = torch.empty(4, 128)
    for _ in range(4):
        q, k = torch.randn(2, 2, 128) / 12
        v = torch.randn(4, 128)
        decay, beta = torch.rand(2, 4)
        kk = k.repeat_interleave(2, 0).unsqueeze(-1)
        qq = q.repeat_interleave(2, 0).unsqueeze(-1)
        expected = expected * decay[:, None, None]
        delta = beta[:, None] * (v - (kk * expected).sum(1))
        expected = expected + kk * delta.unsqueeze(1)
        kernel(q, k, v, decay, beta, state, out)
        torch.testing.assert_close(state, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out, (qq * expected).sum(1), atol=1e-5, rtol=1e-5)


def tiny_checkpoint(root):
    """Same checkpoint conventions as the official weights, with four small decoder layers."""
    config = dict(
        hidden_size=256,
        hc_count=4,
        hc_lowrank=64,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        vocab_size=768,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        ngram_vocab_size_base=101,
        ngram_size=3,
        heads_per_ngram=8,
        split_ngram_parts=4,
        ple_embed_dim=256,
        ple_layer_ids=[2],
        make_ngram_vocab_size_divisible_by=512,
        head_dim=256,
        indexer_head_dim=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        hidden_act="silu",
        pad_token_id=1,
        eos_token_id=2,
        bos_token_id=3,
        dtype="bfloat16",
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    meta = {
        "model_type": "qwen4_moe",
        "text_config": config,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    (root / "config.json").write_text(json.dumps(meta))
    model = Qwen4MoeForCausalLM(AutoConfig.from_pretrained(root).text_config).bfloat16().eval()
    weights = {}
    for key, v in model.state_dict().items():
        name = key.replace("model.", "model.language_model.", 1)
        if ".experts." in name:
            for i, arr in enumerate(v):
                names = ["down"] if "down_proj" in name else ["gate", "up"]
                for op, a in zip(names, arr.chunk(len(names), 0), strict=True):
                    dest = name.rsplit(".", 1)[0] + f".{i}.{op}_proj.weight"
                    weights[dest] = (a.float() * 1000).to(torch.float8_e4m3fn)
                    weights[dest + "_scale_inv"] = torch.full((a.shape[0] // 128, a.shape[1] // 128), 0.001)
        elif ".ngram_embedding.weight" in name:
            for i, arr in enumerate(v.chunk(4)):
                weights[name.replace(".weight", f".shard_{i}.weight")] = (arr.float() * 1000).to(torch.float8_e4m3fn)
            weights[name + "_scale"] = torch.tensor([0.001]).bfloat16()
        else:
            weights[name] = v
    save_file(weights, root / "tiny.safetensors")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, "tiny.safetensors")}))


@requires_sme(2)
@torch.inference_mode()
def test_decoder_cache(tmp_path):
    tiny_checkpoint(tmp_path)
    prompt = torch.randint(4, 500, (1, 12))
    for backend in ("transformers", "torch", "sme", "sme-expanded", "sme-mopa", "sme-mopa-expanded"):
        model = load_model(tmp_path, backend)
        cache = None
        outputs = []
        for step in [prompt, prompt[:, :1], prompt[:, 1:2]]:
            y = model(input_ids=step, cache=cache, use_cache=True, logits_to_keep=1)
            cache = y.cache
            outputs.append(y.logits.float().flatten())
        values = torch.stack(outputs)
        if backend == "transformers":
            ref = values
        assert torch.nn.functional.cosine_similarity(ref, values).min() > 0.999


@requires_sme(2)
def test_bf16_decode_and_prefill():
    from .layers import DenseDecode

    linear = torch.nn.Linear(2048, 512, bias=False, dtype=torch.bfloat16)
    fast = DenseDecode(linear)
    with torch.inference_mode():
        prompt = torch.randn(1, 5, 2048).bfloat16()
        torch.testing.assert_close(fast(prompt), linear(prompt))
        x = prompt[:, :1]
        ref = x.float() @ linear.weight.float().T
        torch.testing.assert_close(fast(x).float(), ref, atol=0.01, rtol=0.01)


def test_generation_stop_and_teacher_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from . import engine

    calls = []
    state = object()

    def predict(*, input_ids, cache, use_cache, logits_to_keep):
        assert use_cache and logits_to_keep == 1
        assert cache is (state if calls else None)
        calls.append(input_ids.flatten().tolist())
        token = {1: 2, 2: 4, 3: 5, 5: 6}[int(input_ids[0, -1])]
        logits = torch.zeros(1, 1, 8)
        logits[0, 0, token] = 1
        return SimpleNamespace(cache=state, logits=logits)

    predict.config = SimpleNamespace(max_position_embeddings=16)
    monkeypatch.setattr(engine, "load_model", lambda *args: predict)
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: str(ids))
    monkeypatch.setattr(engine, "tokenizer", lambda root: tokenizer)
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [7, 4]}))
    runner = engine.Engine(tmp_path)
    prompt = torch.tensor([[0, 1]])
    emitted = []
    result, _ = runner.run(prompt, 8, emit=emitted.append)
    assert result.ids == emitted == [2, 4]
    assert calls == [[0, 1], [2]]
    calls.clear()
    replay, scores = runner.run(prompt, 3, teacher=[3, 5], collect=True)
    assert calls == [[0, 1], [3], [5]]
    assert replay.ids == [2, 5, 6]
    assert torch.stack(scores).argmax(-1).tolist() == replay.ids
    with pytest.raises(ValueError, match="context limit"):
        runner.run(prompt, 16)
    with pytest.raises(ValueError, match="Insufficient teacher"):
        runner.run(prompt, 3, teacher=[1])
