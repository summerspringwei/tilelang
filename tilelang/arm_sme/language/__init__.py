"""CPU TileLang with the Arm streaming vector and matrix dialect."""

from tilelang.cpu.language import *  # noqa: F401,F403
from tilelang.cpu.language import __all__ as _CPU_ALL
from . import sme as sme

__tilelang_dialect__ = "arm_sme"
__all__ = (*_CPU_ALL, "sme")
del _CPU_ALL
