"""Matched empty-body experiment on captured, initialized decode states."""

import ctypes
import time
from statistics import median

from .lower import ENTRY, generate
from .program import bind, compile_mega

# Keep a real streaming instruction and a compiler memory barrier in every
# empty body. A plain return lets the optimizer erase the worker function.
EMPTY = 'asm volatile("ptrue p0.s" ::: "p0", "memory"); return 0; }'


def empty_native(plan):
    """Retain the actual wrapper (including dispatch_apply_f) and typed replay."""
    source = [
        "#include <arm_sme.h>",
        "#include <tl_templates/cpu/common.h>",
        "#include <atomic>",
        "#if defined(__APPLE__)",
        "#include <dispatch/dispatch.h>",
        "#endif",
    ]
    table = type(plan.table).from_buffer_copy(plan.table)
    names = {}
    for i, owner in enumerate(plan.owners):
        if table[20 * i] < 2:
            continue
        kernel = owner[0]
        if kernel in names:
            continue
        j = len(names)
        names[kernel] = f"stub_{j}"
        device = kernel.get_kernel_source()
        name, _, rest = device.split(ENTRY)[1].partition("(")
        params = rest.partition(") {")[0]
        host = kernel.get_kernel_source(False)[len(device) :]
        wrapper = host[host.index("int32_t call(") :].replace("int32_t call(", f"int32_t stub_{j}(")
        source.append(f"__attribute__((noinline)) {ENTRY}empty_{j}({params}) {{ {EMPTY}")
        source.append('extern "C" ' + wrapper.replace(name + "(", f"empty_{j}("))
    module = compile_mega(plan, "\n".join(source))
    for i, owner in enumerate(plan.owners):
        if table[20 * i] >= 2:
            table[20 * i + 1] = ctypes.cast(getattr(module, names[owner[0]]), ctypes.c_void_p).value
    return module, table


class Probe:
    """Keep code and data alive. Only use after a real decode populated lookup IDs."""

    def __init__(self, plan, mega):
        self.plan = plan
        if mega:
            source, _ = generate(plan, empty=EMPTY)
            self.table = type(plan.table).from_buffer_copy(plan.table)
            bind(self, compile_mega(plan, source))
        else:
            self.module, self.table = empty_native(plan)
            self.run = plan.run
            self.bound = (self.table, len(plan.labels))
        self.args = (*self.bound, 1, *plan.io, 1, plan.selected, None)

    def disable_copies(self):
        # Keep the host commands but zero the row lengths and head counts.
        for i, label in enumerate(self.plan.labels):
            if label in ("append_k", "append_v"):
                self.table[20 * i + 6] = 0
            if label == "split_q_gate":
                self.table[20 * i + 7] = 0

    def measure(self, loops):
        start = time.perf_counter_ns()
        for _ in range(loops):
            if self.run(*self.args) < 0:
                raise RuntimeError("Invalid empty replay")
        return (time.perf_counter_ns() - start) / loops / 1000


def measure(native, mega, rounds=31, loops=100):
    probes = [Probe(native, False), Probe(mega, True)]
    with_copies = sample(probes, rounds, loops)
    for probe in probes:
        probe.disable_copies()
    return {"with_copies": with_copies, "dispatch_only": sample(probes, rounds, loops)}


def sample(probes, rounds, loops):
    values = [[], []]
    for _ in range(5):
        for probe in probes:
            probe.measure(loops)
    for r in range(rounds):
        for i in (r % 2, 1 - r % 2):
            values[i].append(probes[i].measure(loops))
    return dict(
        loops=loops,
        rounds=rounds,
        native_us=values[0],
        mega_us=values[1],
        native_median_us=median(values[0]),
        mega_median_us=median(values[1]),
        ratio=median(values[1]) / median(values[0]),
    )
