"""Arithmetic accounting and integration checks for the CPU operator profiler."""

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_moe")
from tilelang.testing import requires_sme

from .checkpoint import load_model
from .profile_aten import PrimitiveProfile
from .profile_ops import Trace, check_work, delta_flops, instrument, projection_timer, summarize
from .test_qwen4 import tiny_checkpoint


def test_projection_and_recurrence_counts():
    trace = Trace()
    trace.phase = "prefill"
    launch = projection_timer(trace, "fused", 8, 16, lambda x, w, ids, y: y.zero_(), 4)
    launch(torch.empty(12, 16), None, torch.empty(3), torch.empty(12, 8))
    launch(torch.empty(4, 16), None, torch.empty(1), torch.empty(4, 8))
    rows = summarize([trace.data])
    for row in rows:
        assert row["flops"] == 2 * 16 * 8 * 16
        assert row["calls"] == 2
        assert row["gflops"] == pytest.approx(row["flops"] / (row["time_ms"] * 1e6))
    assert delta_flops(32, 128) == 3682304


def test_aten_counting():
    a, b = torch.randn(2, 5), torch.randn(5, 3)
    trace = Trace()
    trace.phase = "decode"
    with PrimitiveProfile(trace):
        _ = torch.mm(a, b) + 1
    rows = {r["operator"]: r for r in summarize([trace.data])}
    assert rows["aten.mm.default"]["flops"] == 60
    assert rows["aten.add.Tensor"]["flops"] == 6


@requires_sme(2)
@pytest.mark.parametrize("backend", ["sme", "sme-expanded", "sme-mopa", "sme-mopa-expanded"])
@torch.inference_mode()
def test_measured_decoder(tmp_path, backend):
    tiny_checkpoint(tmp_path)
    model = load_model(tmp_path, backend)
    prompt = torch.arange(5, 17).unsqueeze(0)
    trace = Trace()
    original = torch.nn.functional.linear
    ref = model(input_ids=prompt, use_cache=True, logits_to_keep=1).logits
    with model.register_forward_pre_hook(trace.begin_step, with_kwargs=True), instrument(model, trace):
        out = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
        torch.testing.assert_close(out.logits, ref)
        model(input_ids=prompt[:, :1], cache=out.cache, use_cache=True, logits_to_keep=1)
    assert torch.nn.functional.linear is original
    check_work(trace.data, model.config, 12, 1)
