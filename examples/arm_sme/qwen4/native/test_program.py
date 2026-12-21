"""No external model needed for the native plan tests."""

import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_moe")
from tilelang.testing import requires_sme
from ..checkpoint import load_model
from ..engine import Engine
from ..fused.profile import DispatchCounts
from ..test_qwen4 import tiny_checkpoint
from .program import Program

pytestmark = requires_sme(2)


def make_engine(model):
    engine = Engine.__new__(Engine)
    engine.model = model
    engine.stop = set()
    engine.tokenizer = SimpleNamespace(decode=lambda *args, **kwargs: "")
    return engine


@torch.inference_mode()
@pytest.mark.parametrize("backend", ["sme-native", "sme-native-expanded", "sme-mega", "sme-mega-expanded", "sme-mega-wide"])
def test_replay(tmp_path, backend):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        tiny_checkpoint(tmp_path)
    path = tmp_path / "config.json"
    meta = json.loads(path.read_text())
    meta["text_config"].update(indexer_budget=20, indexer_compress_ratio=4, output_gate_type="sigmoid")
    path.write_text(json.dumps(meta))
    suffix = "-expanded" if backend.endswith("-expanded") else ""
    eager = make_engine(load_model(tmp_path, "sme-fused" + suffix))
    native = make_engine(load_model(tmp_path, backend))
    program = native.model.program
    teacher = [2, 44, 63, 45, 71, 2]
    for prompt in (15, 1, 19, 9):
        ids = torch.arange(4, 4 + prompt).view(1, -1)
        expected, rows = eager.run(ids, 6, teacher=teacher, collect=True)
        emitted = []
        with program.timed() as samples:
            actual, got = native.run(ids, 6, teacher=teacher, collect=True, emit=emitted.append)
        assert len(samples) == (5 if prompt + 5 <= 20 else 0)
        assert actual.ids == expected.ids == emitted
        torch.testing.assert_close(torch.stack(got), torch.stack(rows), rtol=0, atol=0)
    with program.request():
        with pytest.raises(RuntimeError, match="already serving"):
            native.run(ids, 2)
        program.reset(native.model(input_ids=ids).cache)
        with pytest.raises(ValueError, match="vocabulary"):
            program.step(-1)
        with DispatchCounts() as audit:
            program.step(11)
        assert not audit.counts
        if backend.startswith("sme-mega"):
            assert program.metrics["workers"] <= program.metrics["wrappers"] // 3
            # Force a shard validation error while another lane can be
            # waiting for a later region, then restart the same team.
            index = 20 * program.labels.index("lookup") + 4 + 6
            shards = program.table[index]
            program.table[index] = 0
            with pytest.raises(RuntimeError, match="lookup"):
                program.step(11)
            assert program.position == -1
            program.table[index] = shards
            program.reset(native.model(input_ids=ids).cache)
            assert program.step(11) >= 0
        program.position = program.capacity
        with pytest.raises(RuntimeError, match="position"):
            program.step(11)
    with pytest.raises(ValueError, match="budget"):
        Program(native.model, 21)
