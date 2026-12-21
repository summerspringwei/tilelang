"""Exercise independent lexical, convolution, recurrent and KV histories."""

import json
import pytest
import torch

from tilelang.testing import requires_sme
from ..test_qwen4 import tiny_checkpoint
from ..checkpoint import load_model
from .program import BatchProgram

pytestmark = requires_sme(2)


@pytest.mark.parametrize("backend", ["sme-mega-wide", "sme-mega-q4"])
@torch.inference_mode()
def test_batch(tmp_path, backend):
    torch.manual_seed(12)
    tiny_checkpoint(tmp_path)
    path = tmp_path / "config.json"
    meta = json.loads(path.read_text())
    meta["text_config"].update(indexer_budget=20, indexer_compress_ratio=4, output_gate_type="sigmoid")
    path.write_text(json.dumps(meta))
    model = load_model(tmp_path, backend)
    base = model.program
    caches = [model(input_ids=torch.randint(3, 761, (1, 15))).cache for _ in range(8)]
    tokens = [[3 + r, 2, 7 + r, 55, 32 - r] for r in range(8)]
    expected = []
    for cache, ids in zip(caches, tokens, strict=True):
        base.reset(cache)
        rows = []
        for t in ids:
            selected = base.step(t)
            rows.append((selected, base.logits.clone()))
        expected.append(rows)
    for size in (1, 3, 8):
        plan = BatchProgram(model, size)
        with plan.request():
            with pytest.raises(RuntimeError, match="already serving"), plan.request():
                pass
            with pytest.raises(ValueError):
                plan.reset(caches[: size - 1])
            plan.reset(caches[:size])
            with pytest.raises(ValueError):
                plan.step([-1] * size)
            with plan.timed() as samples:
                for j, inputs in enumerate(zip(*tokens[:size], strict=True)):
                    got = plan.step(inputs)
                    for i, idx in enumerate(got):
                        target, logits = expected[i][j]
                        assert idx == target
                        assert torch.equal(logits.view(torch.int16), plan.logits[i].view(torch.int16))
            assert len(samples) == 5
            with pytest.raises(RuntimeError, match="position"):
                plan.step([0] * size)
            plan.reset(caches[:size])
            assert plan.step([row[0] for row in tokens[:size]]) == [row[0][0] for row in expected[:size]]
    for n in (0, 9):
        with pytest.raises(ValueError):
            BatchProgram(model, n)


@torch.inference_mode()
def test_generate(tmp_path):
    from ..native.test_program import make_engine

    tiny_checkpoint(tmp_path)
    engine = make_engine(load_model(tmp_path, "sme-mega-wide"))
    inputs = torch.arange(6, 30).view(3, 8)
    decoder = engine.batch(3)
    expected = [engine.run(x[None], 5, ignore_eos=True)[0].ids for x in inputs]
    assert decoder.run(inputs, 5).ids == expected
    engine.stop = {expected[0][0]}
    stops = [row[: row.index(expected[0][0]) + 1] if expected[0][0] in row else row for row in expected]
    assert decoder.run(inputs, 5).ids == stops
    assert decoder.run(inputs, 1).ids == [[x[0]] for x in expected]
    with pytest.raises(ValueError, match="budget"):
        decoder.run(inputs, decoder.program.capacity)
    with pytest.raises(ValueError, match="vocabulary"):
        decoder.run(-inputs, 5)
