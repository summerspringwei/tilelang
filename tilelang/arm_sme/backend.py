"""SME uses the CPU grid, C++ emitter, host ABI and deferred Cython build."""

from tilelang.backend.execution_backend import ExecutionBackendSpec
from tilelang.backend.host_codegen import STANDARD_HOST_CODEGENS
from tilelang.backend.module import BackendModule, register_backend
from tilelang.cpu.backend import BACKEND as CPU
from tilelang.backend.pass_pipeline import PassPipeline
from .pipeline import SMEPassPipelineBody
from .target import is_sme
from .toolchain import toolchain_stamp

BACKEND = register_backend(
    BackendModule(
        name="arm_sme",
        target_kinds=("c",),
        supports_target=is_sme,
        pipelines={"c": PassPipeline("c", SMEPassPipelineBody)},
        device_codegens={"c": CPU.device_codegens["c"]},
        host_codegens=STANDARD_HOST_CODEGENS,
        toolchain_stamp=toolchain_stamp,
        execution_backends=(ExecutionBackendSpec("cython"),),
    )
)
