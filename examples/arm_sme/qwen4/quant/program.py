"""Substitute low-bit panels only for the three decode bottlenecks."""

import torch

from ..mega.program import MegaProgram
from ..native.program import Program
from . import gemv
from .packing import pack, table

# Leave the small decay/beta projection at checkpoint precision.
DENSE = ("linear_attn.layer.in_proj_qkvz", "linear_attn.layer.out_proj", "head")


class QuantProgram(MegaProgram):
    def __init__(self, model, capacity=None, *, expert_bits=4, pipeline=True):
        self.pipeline = pipeline
        self.lut = table()
        self.expert_bits = expert_bits
        self.panel_bytes = 0
        super().__init__(model, capacity, wide=True)

    def _pack(self, w, bits, scales=None):
        panels = pack(w, bits=bits, fp8_scales=scales)
        self.panel_bytes += sum(t.nbytes for t in panels)
        return panels

    def add(self, label, kernel, *args):
        if label == "dense":
            x, w, y, _ = args
            name = self.weight_name(w, label)
            if name in DENSE:
                workers = 2 if y.numel() % 128 == 0 else 1
                f = gemv.dense(y.numel(), x.numel(), workers, pipeline=self.pipeline)
                return Program.add(self, name, f, x.view(torch.uint16).flatten(), *self._pack(w, 4), self.lut, y, workers)
        if label == "mlp.experts.grouped":
            x, gu, sg, down, sd, ids, y, workers = args
            bits = self.expert_bits
            f = gemv.experts(gu.shape[0], ids.numel(), x.numel(), down.shape[2] * 2, workers, bits=bits, pipeline=self.pipeline)
            return Program.add(
                self, label, f, x.flatten(), *self._pack(gu, bits, sg), *self._pack(down, bits, sd), ids, y, self.lut, workers
            )
        return super().add(label, kernel, *args)
