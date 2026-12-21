"""Single-token megakernel with a private persistent SME team."""

import ctypes
import weakref

from tilelang.arm_sme.toolchain import compile_flags
from tilelang.env import TILELANG_TEMPLATE_PATH

from ..native.abi import compile_host
from ..native.program import Program, ExpertSchedule
from ..mopa import panel
from .lower import generate


def compile_mega(plan, source):
    target = next(owner[0].target for i, owner in enumerate(plan.owners) if plan.table[20 * i] >= 2)
    return compile_host(source, [*compile_flags(target), "-I" + TILELANG_TEMPLATE_PATH, "-pthread"])


def bind(plan, module):
    i, p = ctypes.c_int32, ctypes.c_void_p
    module.decode.argtypes = [p, p, i, i, p, ctypes.c_int64, p, p]
    module.decode.restype = i
    module.create_team.restype = p
    module.destroy_team.argtypes = [p]
    module.destroy_team.restype = None
    team = module.create_team()
    if not team:
        raise RuntimeError("Could not start SME worker team")
    weakref.finalize(plan, module.destroy_team, team)
    plan.run = module.decode
    plan.bound = (team, plan.table)


class MegaProgram(Program):
    def __init__(self, model, capacity=None, *, wide=False):
        self.wide = wide
        super().__init__(model, capacity, schedule=ExpertSchedule(workers=2))

    def add(self, label, kernel, *args):
        # Two persistent lanes on M4 Max. The throughput schedule also
        # parallelizes the smaller BF16 projections, trading extra handoffs
        # for less time streaming the weight panels.
        if label == "dense":
            x, packed, y, workers = args
            if workers != 2 and (workers > 1 or (self.wide and packed.numel() >= 524288)) and y.numel() % 128 == 0:
                kernel = panel(y.numel(), x.numel(), 2, decode=True)
                args = (x, packed, y, 2)
        super().add(label, kernel, *args)

    def _bind(self):
        source, self.metrics = generate(self)
        bind(self, compile_mega(self, source))
