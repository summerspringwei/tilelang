"""SME shares CPU lowering, retaining native BF16 panels for ACLE."""

from tvm import IRModule
from tvm.target import Target

from tilelang.backend.pass_pipeline.pipeline_utils import should_force_let_inline
from tilelang.cpu.pipeline import CPUPassPipelineBody, _should_enable_cpu_parallel


def SMEPassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    if _should_enable_cpu_parallel():
        raise ValueError("Arm SME requires a serial grid. Disable tl.cpu_parallel.")
    if should_force_let_inline():
        raise ValueError("Arm SME requires ordered vector bindings. Disable tl.force_let_inline.")
    return CPUPassPipelineBody(mod, target, native_bf16=True)
