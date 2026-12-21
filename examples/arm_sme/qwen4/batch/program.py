"""Fixed-size, lockstep decode with private histories and shared projection panels."""

import ctypes
from threading import Lock

import torch

from ..kernels import gated_delta
from ..fused.attention import attention
from ..mega.lower import generate
from ..mega.program import MegaProgram, bind, compile_mega
from ..native.experts import grouped_experts
from ..native.program import Program
from ..quant.program import QuantProgram, DENSE
from . import panels
from .experts import routed


class Row(Program):
    """Capture one row's ordinary operators, sharing the existing model's immutable weights."""

    def __init__(self, model, base, batch, index, buffers):
        self.base = base
        self.batch = batch
        self.index = index
        self.buffers = buffers
        self.redirect = {}
        self.activations = []
        self.shared = set()
        self.split_rows = set()
        self.config = model.config
        super().__init__(model, base.capacity, base.schedule)

    def matrix(self, x, key):
        # Each activation is a complete, private BF16 allocation. Producers,
        # consumers and subviews must all see the same row of the new matrix.
        storage = x.untyped_storage()
        ptr = storage.data_ptr()
        if x.nbytes != storage.nbytes() or not x.is_contiguous():
            raise ValueError("Expected a complete activation")
        if ptr in self.redirect:
            return self.redirect[ptr].view(x.dtype)
        if not self.index:
            self.buffers[key] = torch.empty(self.batch, x.numel(), dtype=x.dtype)
        result = self.buffers[key]
        # Keep original storage alive until every aliased view is relocated.
        self.activations.append(x)
        self.redirect[ptr] = result
        return result

    def add(self, label, kernel, *args):
        i = len(self.labels)
        quant = isinstance(self.base, QuantProgram)
        if label == "dense":
            x, w, y, _ = args
            label = self.weight_name(w, label)
            kernel, old = self.base.owners[i]
            workers = old[-1]
            if self.batch > 1:
                x = self.matrix(x, (i, 0))
                y = self.matrix(y, (i, 1))
                n, k = y.shape[1], x.shape[1]
                self.shared.add(i)
                if quant and label in DENSE:
                    kernel = panels.q4(self.batch, n, k, workers)
                else:
                    kernel = panels.bf16(
                        self.batch, n, k, workers, outer=self.batch >= 4, distance=32 if self.batch >= 4 and k >= 8192 else 0
                    )
            if quant and label in DENSE:
                x = x.view(torch.uint16).flatten()
            args = (x, *old[1:-2], y, workers)
        elif label == "mlp.experts.grouped":
            x, gu, sg, down, sd, ids, y, workers = args
            if self.batch > 1:
                self.shared.add(i)
                _, old = self.base.owners[i]
                h = x.numel()
                kernel = routed(self.batch, gu.shape[0], ids.numel(), h, down.shape[2] * 2, workers, quant)
                lut = old[7] if quant else torch.zeros(64, dtype=torch.int8)
                args = (
                    self.matrix(x, (i, 0)).flatten(),
                    *old[1:5],
                    self.matrix(ids, (i, 1)).flatten(),
                    self.matrix(y, (i, 2)).view(-1, h),
                    lut,
                    workers,
                )
            elif quant:
                kernel, old = self.base.owners[i]
                args = (x.flatten(), *old[1:5], ids, y, old[7], workers)
            else:
                kernel = grouped_experts(gu.shape[0], ids.numel(), x.numel(), down.shape[2] * 2, workers, depth=4, stream=8)
        elif label == "gated_delta" and self.config.linear_num_value_heads % 2 == 0:
            q, k, v, decay, beta, state, out = args
            heads, d = v.shape
            kernel = gated_delta(heads, d, heads // len(q), 2, ahead=1)
            args = (q, k, v, decay, beta, state, out.unsqueeze(0), 2)
        elif label == "attention" and self.config.num_attention_heads % 2 == 0:
            q, k, v, gate, ids, scores, y, _ = args
            kernel = attention(q.shape[1], k.shape[1], q.shape[2], 2, 0)
            args = (q, k, v, gate, ids, scores.new_empty((2, scores.shape[1])), y, 2)
        elif (
            self.batch > 1
            and label in ("mix_kernel", "prepare_delta", "convolution", "argmax", "gated_norm")
            or self.batch >= 4
            and label in ("rms", "skinny", "residual", "reduce_experts", "route_one", "packed_swiglu", "rotate")
        ):
            self.split_rows.add(i)
        if label != self.base.labels[i]:
            raise ValueError(f"Capture changed at command {i}")
        super().add(label, kernel, *args)

    def _bind(self):
        if self.labels != self.base.labels:
            raise ValueError("Incompatible model captures")
        # Apply relocation once at capture time, including split/append pseudo-ops.
        for i, owner in enumerate(self.owners):
            opcode = self.table[20 * i]
            if opcode == 2:
                args = (owner[1], None, None, owner[4])
            else:
                args = owner[::-1] if opcode == 0 else owner if opcode == 1 else owner[1]
            for j, t in enumerate(args):
                if not isinstance(t, torch.Tensor):
                    continue
                ptr = t.untyped_storage().data_ptr()
                if ptr not in self.redirect:
                    continue
                slot = 20 * i + 4 + j
                if self.table[slot] != t.data_ptr():
                    raise ValueError("Activation alias does not match the native ABI")
                self.table[slot] = self.redirect[ptr][self.index].data_ptr() + t.data_ptr() - ptr
        if self.batch > 1:
            self.logits = self.redirect[self.logits.data_ptr()][self.index]
        del self.activations, self.redirect, self.buffers


class BatchProgram:
    """One native invocation for B cached tokens at the same position."""

    request = Program.request
    timed = Program.timed

    @torch.inference_mode()
    def __init__(self, model, batch):
        base = getattr(model, "program", None)
        if not isinstance(base, MegaProgram) or not base.wide or getattr(base, "expert_bits", 4) != 4:
            raise ValueError("Batch decode requires sme-mega-wide or sme-mega-q4")
        if not 1 <= batch <= 8:
            raise ValueError("Expected 1 to 8 requests")
        self.batch = batch
        self.lock = Lock()
        self.position = -1
        self.capacity = base.capacity
        self.vocab = base.vocab
        self._elapsed = None
        buffers = {}
        self.plans = [Row(model, base, batch, i, buffers) for i in range(batch)]
        first = self.plans[0]
        self.shared = first.shared
        self.split_rows = first.split_rows
        self.labels = first.labels
        self.owners = first.owners
        self.table = (ctypes.c_uint64 * (len(first.table) * batch))(*(v for plan in self.plans for v in plan.table))
        self.inputs = [ctypes.c_int64.from_address(p.input.data_ptr()) for p in self.plans]
        self.outputs = [ctypes.c_int32.from_address(p.output.data_ptr()) for p in self.plans]
        self.logits = [p.logits for p in self.plans]
        source, self.metrics = generate(self)
        bind(self, compile_mega(self, source))

    def reset(self, caches):
        self.position = -1
        if len(caches) != self.batch or len({c.position for c in caches}) != 1:
            raise ValueError("Expected one equal-length history per row")
        for plan, cache in zip(self.plans, caches, strict=True):
            plan.reset(cache)
        self.position = caches[0].position

    def step(self, tokens):
        if len(tokens) != self.batch or any(not 0 <= t < self.vocab for t in tokens):
            raise ValueError("Expected one valid vocabulary ID per row")
        for slot, token in zip(self.inputs, tokens, strict=True):
            slot.value = token
        first = self.plans[0]
        rc = self.run(*self.bound, self.position, *first.io, tokens[0], first.selected, self._elapsed)
        if self._elapsed is not None:
            self.samples.append(list(self._elapsed))
        if rc < 0:
            self.position = -1
            name = "position" if rc == -1 else self.labels[-rc - 2]
            raise RuntimeError(f"Batch decode failed at {name}")
        self.position += 1
        return [out.value for out in self.outputs]
