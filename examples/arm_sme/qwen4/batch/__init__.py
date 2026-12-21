"""Greedy text generation for equal-length, unpadded requests."""

from dataclasses import dataclass
from time import perf_counter

import torch

from .program import BatchProgram


@dataclass
class BatchResult:
    text: list[str]
    ids: list[list[int]]
    prefill_s: float
    decode_s: float


class BatchDecoder:
    """Reusable fixed-size decode team. Prefill each unpadded prompt independently."""

    def __init__(self, engine, batch):
        self.engine = engine
        self.program = BatchProgram(engine.model, batch)

    @torch.inference_mode()
    def run(self, inputs, count, *, ignore_eos=False):
        """Decode a CPU int64 matrix of token IDs. Finished rows keep computing but discard later tokens."""
        plan = self.program
        if inputs.device.type != "cpu" or inputs.dtype != torch.int64:
            raise ValueError("Expected CPU int64 token IDs")
        if inputs.ndim != 2 or inputs.shape[0] != plan.batch or not inputs.shape[1] or count < 1:
            raise ValueError("Expected a nonempty prompt per row and a positive output length")
        if inputs.shape[1] + count - 1 > plan.capacity:
            raise ValueError("Request exceeds the full-history budget")
        if int(inputs.min()) < 0 or int(inputs.max()) >= plan.vocab:
            raise ValueError("Token outside vocabulary")
        result = [[] for _ in range(plan.batch)]
        done = [False] * plan.batch
        model = self.engine.model
        with plan.request():
            start = perf_counter()
            outputs = [model(input_ids=row.unsqueeze(0)) for row in inputs]
            tokens = [model.select_token(output.logits[0, -1]) for output in outputs]
            if count > 1:
                plan.reset([output.cache for output in outputs])
            prefill = perf_counter() - start
            start = perf_counter()
            for j in range(count):
                if j:
                    tokens = plan.step(tokens)
                for i, t in enumerate(tokens):
                    if not done[i]:
                        result[i].append(t)
                        done[i] = not ignore_eos and t in self.engine.stop
                if all(done):
                    break
            elapsed = perf_counter() - start
        return BatchResult([self.engine.tokenizer.decode(row, skip_special_tokens=True) for row in result], result, prefill, elapsed)

    def generate(self, prompts, max_new_tokens=64, effort="off"):
        rows = [self.engine.encode(p, effort) for p in prompts]
        if len(rows) != self.program.batch or len({x.numel() for x in rows}) != 1:
            raise ValueError("Group requests by tokenized length before batch generation")
        return self.run(torch.cat(rows), max_new_tokens)
