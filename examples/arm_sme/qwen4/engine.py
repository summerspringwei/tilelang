"""Local Qwen4 generation with a fresh Transformers cache per request."""

import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from transformers import GenerationConfig

from .checkpoint import DEFAULT_MODEL, load_model, tokenizer


@dataclass
class Result:
    text: str
    ids: list[int]
    prompt_tokens: int
    prefill_s: float
    decode_s: float

    @property
    def decode_rate(self):
        return (len(self.ids) - 1) / self.decode_s if self.decode_s and len(self.ids) > 1 else 0.0


class Engine:
    def __init__(self, root=DEFAULT_MODEL, backend="sme-mopa", **options):
        self.tokenizer = tokenizer(root)
        self.model = load_model(root, backend, **options)
        eos = GenerationConfig.from_pretrained(root, local_files_only=True).eos_token_id
        self.stop = set(eos if isinstance(eos, list) else [eos])

    def encode(self, prompt, effort="off"):
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        encoded = self.tokenizer.apply_chat_template(
            messages, reasoning_effort=effort, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        return encoded["input_ids"]

    @torch.inference_mode()
    def run(self, inputs, count, *, teacher=None, collect=False, ignore_eos=False, emit=None):
        """Generate greedily, or replay a fixed continuation for a paired benchmark."""
        if count < 1 or inputs.ndim != 2 or inputs.shape[0] != 1 or not inputs.shape[1]:
            raise ValueError("Supply one non-empty request and a positive token count")
        if teacher is not None and len(teacher) < count - 1:
            raise ValueError("Insufficient teacher tokens")
        if inputs.shape[1] + count > self.model.config.max_position_embeddings:
            raise ValueError("Request exceeds the model context limit")
        program = getattr(self.model, "program", None)
        # A request crossing the sparse attention budget needs all index keys,
        # so it must use the eager cache starting with the very first step.
        native = program is not None and count > 1 and inputs.shape[1] + count - 1 <= program.capacity
        with program.request() if native else nullcontext() as plan:
            return self._generate(inputs, count, teacher, collect, ignore_eos, emit, plan)

    def _generate(self, inputs, count, teacher, collect, ignore_eos, emit, plan):
        # Fresh, unpadded requests only. Never bypass the compression cache if
        # any decode step in the request can exceed the indexer budget.
        short = inputs.shape[1] + count - 1 <= getattr(self.model, "tl_full_history_limit", 0)
        decode_options = {"tl_full_history": True} if short else {}
        cache = None
        predictions = []
        scores = []
        step_input = inputs
        decode = 0.0
        select = getattr(self.model, "select_token", None)
        for i in range(count):
            start = time.perf_counter()
            if i and plan is not None:
                token = plan.step(step_input)
                logits = plan.logits
            else:
                outputs = self.model(input_ids=step_input, cache=cache, use_cache=True, logits_to_keep=1, **(decode_options if i else {}))
                cache = outputs.cache
                logits = outputs.logits[0, -1]
                token = select(logits) if select is not None else int(logits.argmax())
                if plan is not None:
                    plan.reset(cache)
            elapsed = time.perf_counter() - start
            if i == 0:
                prefill = elapsed
            else:
                decode += elapsed
            if collect:
                scores.append(logits.float().clone())
            predictions.append(token)
            if emit is not None:
                emit(token)
            if teacher is None and not ignore_eos and token in self.stop:
                break
            if i + 1 < count:
                next_id = token if teacher is None else teacher[i]
                step_input = int(next_id) if plan is not None else torch.tensor([[next_id]], dtype=torch.long)
        answer = self.tokenizer.decode(predictions, skip_special_tokens=True)
        return Result(answer, predictions, inputs.shape[1], prefill, decode), scores

    def batch(self, size):
        """Compile a reusable decode plan for 1–8 equal-length, unpadded requests."""
        from .batch import BatchDecoder

        return BatchDecoder(self, size)

    def generate(self, prompt, max_new_tokens=64, effort="off", stream=False):
        streamer = None
        if stream:
            from transformers import TextStreamer

            streamer = TextStreamer(self.tokenizer, skip_special_tokens=True)

        def emit(token):
            streamer.put(torch.tensor([token]))

        result, _ = self.run(self.encode(prompt, effort), max_new_tokens, emit=emit if stream else None)
        if streamer is not None:
            streamer.end()
        return result
