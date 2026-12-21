"""Bind and own CPU call arguments for repeated synchronous generation."""

import ctypes
from contextlib import contextmanager
from threading import Lock
from typing import NamedTuple
from functools import lru_cache
from pathlib import Path

import torch

from .abi import signature, compile_host
from .capture import current


@lru_cache(None)
def runner(signatures):
    cases = []
    for opcode, types in enumerate(signatures, 3):
        args = ", ".join(f"reinterpret_cast<{t}>(a[{i}])" if t.endswith("*") else f"int32_t(a[{i}])" for i, t in enumerate(types))
        cases.append(f"case {opcode}: return reinterpret_cast<int32_t (*)({', '.join(types)})>(op.address)({args});")
    code = Path(__file__).with_name("runner.cc").read_text().replace("// TYPED_CALLS", "\n".join(cases))
    fn = compile_host(code).replay
    i, p = ctypes.c_int32, ctypes.c_void_p
    fn.argtypes = [p, i, i, i, p, ctypes.c_int64, p, p]
    fn.restype = i
    return fn


def address(kernel):
    return ctypes.cast(kernel.adapter.lib.call, ctypes.c_void_p).value


class ExpertSchedule(NamedTuple):
    workers: int = 8
    lookahead: int = 16
    depth: int = 2
    vector_route: bool = True


DEFAULT_SCHEDULE = ExpertSchedule()


class Program:
    """Prebind a fixed, single-request plan. All referenced tensors stay alive."""

    @torch.inference_mode()
    def __init__(self, model, capacity=None, schedule=DEFAULT_SCHEDULE):
        limit = min(model.config.indexer_budget, model.config.max_position_embeddings)
        if capacity is None:
            capacity = limit
        if not 1 <= capacity <= limit:
            raise ValueError("Native decode requires a capacity within the full-history budget")
        self.lock = Lock()
        self._elapsed = None
        self.samples = []
        self.names = {v.data_ptr(): name for name, v in model.named_buffers() if v.numel() and name.endswith((".packed", ".weight"))}
        self.capacity = capacity
        self.schedule = schedule
        self.owners = []
        self.labels = []
        self.types = {}
        self.rows = []
        self.input = torch.empty(1, 1, dtype=torch.int64)
        self.output = torch.empty(1, dtype=torch.int32)
        self.vocab = model.config.vocab_size
        handle = current.set(self)
        try:
            result = model(input_ids=self.input)
            self.state = result.cache
            self.logits = result.logits.view(-1)
            self.add("argmax", model.best, self.logits.view(torch.uint16), self.output)
        finally:
            current.reset(handle)
        self.table = (ctypes.c_uint64 * len(self.rows))(*self.rows)
        self._bind()
        self.io = (capacity, self.input.data_ptr())
        self.selected = self.output.data_ptr()
        self.position = -1
        del self.rows, self.names

    def _bind(self):
        self.run = runner(tuple(self.types))
        self.bound = (self.table, len(self.labels))

    def record(self, label, opcode, fn, args, position=0, length=0):
        if len(args) > 16 or max(position, length) > len(args):
            raise ValueError(f"Invalid call width for {label}")
        self.labels.append(label)
        self.rows.extend([opcode, fn, position, length, *args, *([0] * (16 - len(args)))])

    def weight_name(self, weight, default):
        name = self.names.get(weight.data_ptr(), default)
        if name.startswith("layers."):
            name = name.split(".", 2)[2]
        return name.removesuffix(".packed").removesuffix(".weight")

    def add(self, label, kernel, *args):
        sig = signature(kernel)
        adapter = kernel.adapter
        if len(args) != len(adapter.params):
            raise ValueError(f"Invalid parameter count for {label}")
        check = adapter.cython_wrapper
        buffers = list(args)
        check._check_buffer_device(buffers)
        check._check_buffer_dtype(buffers)
        check._check_static_shape(buffers)
        check._check_static_strides(buffers)
        check._check_static_contiguous(buffers)
        values = []
        for arg, t in zip(args, sig):
            if t.endswith("*"):
                if arg.device.type != "cpu" or not arg.is_contiguous() or not arg.numel():
                    raise ValueError(f"Expected a contiguous CPU buffer for {label}")
                values.append(arg.data_ptr())
            else:
                if not isinstance(arg, int) or not 0 <= arg < 2**31:
                    raise ValueError(f"Invalid scalar for {label}")
                values.append(arg)
        position = len(args) if label in ("angles", "convolution") else 0
        length = 0
        for var, (kind, buf, dim, scale) in adapter.dynamic_symbolic_map.items():
            extent = args[buf].shape[dim] if kind == 0 else args[buf].stride(dim) * scale
            if label == "attention" and str(var) == "n":
                if extent != self.capacity:
                    raise ValueError("Incorrect KV extent")
                length = len(values) + 1
            values.append(extent)
        if label == "attention" and not length:
            raise ValueError("Missing dynamic attention extent")
        if label in ("dense", "expert"):
            label = self.weight_name(args[1], label)
        self.owners.append((kernel, args))
        opcode = self.types.setdefault(sig, 3 + len(self.types))
        self.record(label, opcode, address(kernel), values, position, length)

    def append(self, cache, name, row):
        if len(row) != 1 or not row.is_contiguous():
            raise ValueError("Only single KV rows can be appended")
        target = torch.empty((self.capacity, *row.shape[1:]), dtype=row.dtype)
        cache[name] = target
        self.owners.append((row, target))
        self.record("append_" + name, 0, 0, [target.data_ptr(), row.data_ptr(), row.nbytes])
        return target

    def split(self, pair):
        if len(pair) != 1 or not pair.is_contiguous() or pair.shape[-1] % 2:
            raise ValueError("Invalid Q/gate pair")
        _, heads, width = pair.shape
        q = torch.empty(1, heads, width // 2, dtype=pair.dtype)
        gate = torch.empty_like(q)
        self.owners.append((pair, q, gate))
        self.record("split_q_gate", 1, 0, [pair.data_ptr(), q.data_ptr(), gate.data_ptr(), heads, q.nbytes // heads])
        return q, gate

    def lookup(self, kernel, index, table, y):
        if signature(kernel) != ("int64_t*", "uint8_t*", "uint16_t*", "uint16_t*", "int32_t", "int32_t"):
            raise ValueError("Unexpected n-gram lookup ABI")
        shards = (ctypes.c_void_p * len(table.shards))(*(s.data_ptr() for s in table.shards))
        self.owners.append((kernel, index, table, shards, y))
        self.record(
            "lookup",
            2,
            address(kernel),
            [
                index.data_ptr(),
                ctypes.addressof(shards),
                table.lut.data_ptr(),
                y.data_ptr(),
                index.numel(),
                table.rows,
                len(shards),
                table.width,
            ],
        )

    @torch.inference_mode()
    def reset(self, cache):
        if not 0 < cache.position < self.capacity:
            raise ValueError("Invalid prompt length")
        self.position = -1
        for src, dst in zip(cache.layers, self.state.layers, strict=True):
            for name, buf in dst.items():
                target = buf[: cache.position] if name in ("k", "v") else buf
                target.copy_(src[name])
        for layer, data in self.state.lexical.items():
            for name, buf in data.items():
                buf.copy_(cache.lexical[layer][name])
        self.position = cache.position

    @contextmanager
    def request(self):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("The native decoder is already serving a request")
        try:
            yield self
        finally:
            self.position = -1
            self.lock.release()

    @contextmanager
    def timed(self):
        self.samples = []
        self._elapsed = (ctypes.c_int64 * len(self.labels))()
        try:
            yield self.samples
        finally:
            self._elapsed = None

    def step(self, token):
        if not 0 <= token < self.vocab:
            raise ValueError("Token outside vocabulary")
        selected = self.run(*self.bound, self.position, *self.io, token, self.selected, self._elapsed)
        if self._elapsed is not None:
            self.samples.append(list(self._elapsed))
        if selected < 0:
            self.position = -1
            label = "position" if selected == -1 else self.labels[-selected - 2]
            raise RuntimeError(f"Native decode failed at {label}")
        self.position += 1
        return selected
