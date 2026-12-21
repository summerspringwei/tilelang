"""Check panel permutation, block scaling, dynamic activations and complete replay."""

import json

import pytest
import torch

from tilelang.testing import requires_sme
from ..mopa import pack_experts, pack_panel
from .gemv import dense, experts
from .packing import encode, pack, table, LEVELS


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        yield


def reference(x, w, bits, fp8_scale=None):
    # Use the original row-major matrix, independently of the SME lane order.
    a = x.float().reshape(-1, 128)
    step = a.abs().amax(-1).clamp_min(1e-20) / 127
    # Match the kernel reciprocal multiply before rounding at half steps.
    q = (a * step[:, None].reciprocal()).round()
    codes, scale = encode(w.float().reshape(w.shape[0], -1, 128), bits)
    if bits == 4:
        codes = torch.tensor(LEVELS)[codes.long()]
    if fp8_scale is not None:
        scale *= fp8_scale.repeat_interleave(128, dim=0)
    return ((codes.float() * q).sum(-1) * (scale * step)).sum(-1)


@requires_sme(2)
@pytest.mark.parametrize("workers", [1, 2])
def test_projection(workers):
    n, k = 256, 512
    w = torch.randn(n, k).bfloat16()
    w[7] = 0
    x = torch.randn(k).bfloat16()
    x[128:256] = 0
    y = torch.empty(1, n, dtype=torch.bfloat16)
    packed = pack(pack_panel(w, 64))
    f = dense(n, k, workers)
    f(x.view(torch.uint16), *packed, table(), y, workers)
    torch.testing.assert_close(y[0], reference(x, w, 4).bfloat16(), rtol=0.008, atol=1e-4)
    assert (y.float() - w.float() @ x.float()).norm() / y.float().norm() < 0.15
    x.zero_()
    f(x.view(torch.uint16), *packed, table(), y, workers)
    assert y.count_nonzero() == 0


@requires_sme(2)
@pytest.mark.parametrize("bits", [4, 8])
def test_experts(bits):
    e, h, d = 5, 384, 256
    ids = torch.tensor([4, 2, 1, 2, 0], dtype=torch.int32)
    x = torch.randn(h).bfloat16()

    def weights(n, k):
        w = (torch.randn(e, n, k) * 60).clamp(-448, 448).to(torch.float8_e4m3fn)
        scales = torch.rand(e, n // 128, k // 128) * 0.001
        return w, scales, pack(pack_experts(w.view(torch.int8)), bits=bits, fp8_scales=scales)

    gu, sg, a = weights(2 * d, h)
    down, sd, b = weights(h, d)
    y = torch.empty(len(ids), h)
    f = experts(e, len(ids), h, d, 2, bits=bits)
    args = (x.view(torch.uint16), *a, *b, ids, y, table(), 2)
    f(*args)
    for row, i in zip(y, ids, strict=True):
        gate, up = reference(x, gu[i], bits, sg[i]).bfloat16().chunk(2)
        z = torch.nn.functional.silu(gate.float()).bfloat16() * up
        expected = reference(z, down[i], bits, sd[i])
        assert (row - expected).norm() / expected.norm() < 0.003
    ids[2] = e
    with pytest.raises(RuntimeError):
        f(*args)


def test_invalid():
    with pytest.raises(ValueError):
        dense(128, 257)
    with pytest.raises(ValueError):
        experts(4, 5, 256, 128)
    with pytest.raises(ValueError):
        pack(torch.empty(1, 64, 128), bits=2)


@requires_sme(2)
@torch.inference_mode()
def test_quant_program(tmp_path):
    pytest.importorskip("transformers.models.qwen4_moe")
    from ..test_qwen4 import tiny_checkpoint
    from ..native.test_program import make_engine
    from ..checkpoint import load_model
    from ..mega.program import MegaProgram
    from .bench_pipeline import SharedPanels, traffic

    tiny_checkpoint(tmp_path)
    path = tmp_path / "config.json"
    meta = json.loads(path.read_text())
    meta["text_config"].update(indexer_budget=20, indexer_compress_ratio=4, output_gate_type="sigmoid")
    path.write_text(json.dumps(meta))
    engine = make_engine(load_model(tmp_path, "sme-mega-q4"))
    model = engine.model
    quant = model.program
    baseline = MegaProgram(model, wide=True)
    cache = {}
    direct = SharedPanels(model, cache, False)
    replay = SharedPanels(model, cache, True)
    assert direct.panel_bytes == replay.panel_bytes == sum(t.nbytes for pair in cache.values() for t in pair)
    assert traffic(direct) == traffic(replay) == traffic(quant)
    assert quant.labels == baseline.labels
    assert quant.panel_bytes > 0
    assert quant.metrics["workers"] == 2
    for n in (12, 18):
        ids = torch.arange(3, n + 3).view(1, -1)
        teacher = [2, 15, 46, 25]
        model.program = baseline
        _, ref = engine.run(ids, 5, teacher=teacher, collect=True)
        model.program = quant
        with quant.timed() as steps:
            _, got = engine.run(ids, 5, teacher=teacher, collect=True)
        assert len(steps) == (4 if n == 12 else 0)
        assert torch.equal(got[0], ref[0])
        if n == 18:
            assert torch.equal(torch.stack(ref), torch.stack(got))
        else:
            assert torch.isfinite(torch.stack(got)).all()
            _, again = engine.run(ids, 5, teacher=teacher, collect=True)
            assert torch.equal(torch.stack(got), torch.stack(again))


@requires_sme(2)
@pytest.mark.parametrize("k", [512, 2048, 4096])
def test_pipeline_dense_exact(k):
    # Include all nibble values, distinct scales, and an all-zero activation block.
    n = 256
    x = torch.randn(k).bfloat16()
    x[128:256] = 0
    w = torch.randint(256, (1, n // 64, k // 4, 128), dtype=torch.uint8)
    scales = torch.rand(1, n // 64, k // 128, 64)
    args = (x.view(torch.uint16), w, scales, table())
    ref = torch.empty(1, n, dtype=torch.bfloat16)
    out = torch.full_like(ref, float("nan"))
    dense(n, k, pipeline=False)(*args, ref, 2)
    kernel = dense(n, k)
    assert "svldnt1_u8_x4" in kernel.get_kernel_source()
    assert "svprfw" in kernel.get_kernel_source()
    kernel(*args, out, 2)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@requires_sme(2)
def test_pipeline_experts_exact():
    e, h, d = 4, 2048, 512
    x = torch.randn(h).bfloat16()
    ids = torch.tensor([3, 0, 2, 3], dtype=torch.int32)

    def panels(n, k):
        w = torch.randint(256, (e, n // 64, k // 4, 128), dtype=torch.uint8)
        scales = torch.rand(e, n // 64, k // 128, 64) * 0.001
        return w, scales

    args = (x.view(torch.uint16), *panels(2 * d, h), *panels(h, d), ids)
    ref = torch.empty(len(ids), h)
    out = torch.full_like(ref, float("nan"))
    experts(e, len(ids), h, d, pipeline=False)(*args, ref, table(), 2)
    kernel = experts(e, len(ids), h, d)
    kernel(*args, out, table(), 2)
    assert torch.isfinite(out).all()
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
    # Both the ordinary route and the prefetched route must be validated.
    for slot, invalid in ((0, -1), (1, e)):
        ids[slot] = invalid
        with pytest.raises(RuntimeError):
            kernel(*args, out, table(), 2)
        ids[slot] = 0
