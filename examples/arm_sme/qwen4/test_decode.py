"""Tests for batch-one decode schedules and cache semantics."""

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_moe")
from tilelang.testing import requires_sme

from .checkpoint import load_model
from .decode import conv_step, dense_mla, expert_gemv, pack_mla
from .delta import cached_conv, causal_silu
from .engine import Engine
from .optimized import PanelExperts
from .test_qwen4 import tiny_checkpoint


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        yield


@requires_sme(2)
@pytest.mark.parametrize("tasks,ahead,pipeline", [(1, 0, False), (2, 32, True)])
def test_widening_mla(tasks, ahead, pipeline):
    x = torch.randn(1, 256, dtype=torch.bfloat16)
    w = torch.randn(512, 256, dtype=torch.bfloat16)
    y = torch.empty(1, 512, dtype=torch.bfloat16)
    dense_mla(512, 256, tasks, ahead, pipeline)(x, pack_mla(w), y, tasks)
    ref = x.float() @ w.float().T
    torch.testing.assert_close(y.float(), ref, rtol=0.005, atol=0.001)


@requires_sme(2)
@torch.inference_mode()
def test_scaled_dot_mla():
    codes = torch.randn(5, 256, 384).to(torch.float8_e4m3fn)
    scales = torch.rand(5, 2, 3)
    old = PanelExperts(codes, scales, True)
    fast = PanelExperts(codes, scales, True, fast_decode=True)
    for ids in (torch.tensor([4]), torch.tensor([3, 0, 4, 2, 3])):
        x = torch.randn(ids.numel(), 384).bfloat16()
        torch.testing.assert_close(fast(x, ids.int(), False), old(x, ids.int(), False), atol=0, rtol=0)
    with pytest.raises(RuntimeError):
        fast(x, torch.tensor([0, 1, 2, 3, -1], dtype=torch.int32), False)


def test_schedule_validation():
    with pytest.raises(ValueError):
        expert_gemv(1, 128, 128, lookahead=128)
    with pytest.raises(ValueError):
        dense_mla(128, 256, workers=2)
    with pytest.raises(ValueError):
        conv_step(31)


@requires_sme(2)
def test_fused_conv_cache():
    c = 256
    cache = torch.randn(1, c, 4, dtype=torch.bfloat16)
    expected = cache.clone()
    weight = torch.randn(4, c).T
    for _ in range(9):
        x = torch.randn(1, 1, c, dtype=torch.bfloat16)
        expected = torch.cat([expected[..., 1:], x.transpose(1, 2)], dim=-1)
        y = cached_conv(conv_step(c), cache, x, weight)
        ref = causal_silu(expected, weight, 1).transpose(1, 2)
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)
        torch.testing.assert_close(y, ref, rtol=0, atol=0)


@requires_sme(2)
@torch.inference_mode()
def test_short_history_guard(tmp_path):
    tiny_checkpoint(tmp_path)
    model = load_model(tmp_path, "sme-mopa")
    # Keep the real cache and model. Only token decoding is irrelevant here.
    runner = Engine.__new__(Engine)
    runner.model = model
    runner.tokenizer = type("Tokenizer", (), {"decode": lambda *args, **kwargs: ""})()
    x = torch.arange(5, 17).unsqueeze(0)
    teacher = [8, 9, 10, 11, 12]
    calls = []
    indexer = next(block.self_attn.indexer for block in model.model.layers if hasattr(block, "self_attn"))
    with indexer.register_forward_pre_hook(lambda *args: calls.append(1)):

        def replay(limit):
            calls.clear()
            model.tl_full_history_limit = limit
            _, logits = runner.run(x, len(teacher), teacher=teacher, collect=True)
            return torch.stack(logits), len(calls)

        # The last cached input is token 16. A limit of 15 must keep the
        # entire compression history available, including the earliest step.
        ref, n = replay(15)
        assert n == 5
        fast, n = replay(16)
        assert n == 1
        assert torch.nn.functional.cosine_similarity(fast, ref).min() > 0.9999
