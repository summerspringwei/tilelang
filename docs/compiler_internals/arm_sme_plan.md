# Arm SME implementation plan

Baseline is TileLang 66134e0e and ZAStencil d7f6c96 on Apple M4 Max, Apple Clang 21.

## Findings

- The backend registry resolves a manifest and an execution spec once. CUDA and CuTeDSL demonstrate mutually exclusive variants. The CPU backend owns TVM c and llvm, serial launch lowering, storage planning, layout inference, host/device splitting, and scalar GEMM. Its C++ printer inherits the common C base. The Cython adapter builds source with the CPU toolchain and supplies the ordinary CPU ABI. No TileLang SME dialect or SME instruction selector was present.
- ZAStencil uses ACLE in this revision. A streaming function owns ZA. Each FP32 vector has 16 lanes. The four 16 by 16 ZA tiles can also be addressed as 16 groups of four vectors. These views alias. Scalar coefficients in the star case are ordered north, west, center, east, south. Box coefficients are row-major. The original grids include halos and extra space for vector reads.
- Direct MLA uses 4 by 256 blocks and reuses one loaded input row across output rows. Stars form right shifts with EXT and pack coefficients for high radii. Dense box MOPA uses 16 by 64 tiles with reversed, zero-padded coefficient columns. The cache-resident radii 2 and 3 recycle half the tile every eight rows. Star MOPA transposes 64 by (64 + 2r) through ZA and combines two banded products. Large grids use prefetch and non-temporal stores.

## Steps and acceptance checks

1. Register an explicit arm_sme variant of TVM c using a target key, with sme and sme2 aliases. Keep auto detection and plain c/llvm unchanged. Reuse standard c/llvm host codegen and deferred C++ compilation through cython only. Keep optional Arm headers in generated code so building TileLang needs no Arm SDK. Reject incompatible execution modes and parallel ZA sharing.
2. Add a dialect extending CPU launches with opaque, ordered TIR operations. Represent sizeless vectors, predicates and tuples as local values, keeping ZA implicit and owned by the kernel. Generate ACLE in the CPU printer with a locally streaming, new-ZA body and ordinary external ABI. Validate arguments and distinguish SME from SME2. Include a low-level path for additional ACLE operations. Test source generation without SME hardware and guard native execution.
3. Integrate T.gemm selection and lowering. Exercise transposed panels, accumulation, partial tiles and a conventional GEMM. Keep scalar fallback for unsupported formats. Cover widening outer products relevant to inference and document required packed layouts.
4. Implement all ten FP32 stencil programs as parameterized TileLang kernels. Preserve the original path selection, layout, coefficient preparation and memory policy. Keep the original tree separate and use it only as an oracle and benchmark. Check the streaming vector length for specialized schedules. Reject unsupported sizes and prevent reads outside allocations.
5. Rebuild from the pinned TVM source. Run registry, CPU regression, lowering, numerical and negative tests. Check generated instructions. Compare every radius to independent references with asymmetric data, exercise both cache regimes, and check halo integrity.
6. Benchmark original and generated machine code on the same machine with matching inputs, layout, QoS and compiler flags. Exclude JIT and coefficient preparation from timed regions. Report medians of repeated runs, per-case throughput ratios and residual gaps. Use 95% of native throughput per case as an initial tuning criterion. Include reproducible commands and list any untested ISA features separately.

## Implementation and verification

The [compiler overview](arm_sme_passes/overview.svg) shows where SME
specializes the CPU pipeline. The [ordered pass diagram](arm_sme_passes/pass_order.svg)
marks each shared, optional and excluded call in the CPU pipeline body.
The diagrams describe the local implementation based on 66134e0e.

The [backend](../../tilelang/arm_sme/backend.py) selects the ordinary CPU
device printer and the existing Cython execution path. Ordered calls keep ZA
and ZT0 effects visible in TIR. The [dialect](../../tilelang/arm_sme/language/sme.py)
provides typed tile views and instruction wrappers, plus a compiler-checked
ACLE entry point. [GEMM](../../tilelang/arm_sme/op/gemm.py) uses scalable
vector lengths. The [INT4 projection](../../examples/arm_sme/linear_int4.py)
and [stencils](../../examples/arm_sme/zastencil.py) specialize for the M4 Max.

The [programming guide](../../examples/arm_sme/README.md) covers supported
operations, layout requirements, compiler restrictions and commands.
The [measurement report](../../examples/arm_sme/results.md) records the
complete comparison with the original checkout. Assembly inspection of the
four schedules showed SMSTART and SMSTOP, FMLA for the direct path, FMOPA
for the matrix paths, and PRFW and STNT1W on the large-grid schedules.

The implementation uses serial CPU grids. A parallel schedule would need
each worker to own streaming state and independent scratch. Additional
optional ISA extensions require tests on compatible machines.
