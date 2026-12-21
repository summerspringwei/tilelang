# TileLang on Arm SME

These examples use the ordinary TileLang compiler and Cython launch path.
The native C++ printer emits Arm C Language Extensions (ACLE) calls.
TileLang itself can be built on a host without Arm headers. Hardware execution
was tested on an M4 Max with Apple Clang 21.

## Build and run

From the TileLang root with an activated Python environment and CMake and Ninja available, run

```sh
git submodule update --init --recursive
python -m pip install -r requirements.txt cython pytest packaging
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
export PYTHONPATH="$PWD:$PYTHONPATH"
python -m pytest -q testing/python/arm_sme testing/python/target/test_tilelang_target_sme.py
python examples/arm_sme/linear_int4.py
```

See the [M4 Max bandwidth report](BANDWIDTH.md) for checked read and copy
kernels, native ZAStencil results and the Metal comparison. Use
`T.sme.load(..., streaming=True)` and `T.sme.store(..., streaming=True)`
to request non-temporal transfers.

## Programming model

Use `from tilelang.arm_sme import language as T`. Pass `target="sme"` for
streaming vector and matrix operations or `target="sme2"` for vector groups,
grouped arithmetic and ZT0. The normal CPU grid executes serially. Each
function starts with private ZA state and returns through an ordinary C ABI.
Keep calls to unrelated libraries outside streaming loops.

| Object | Interface | Semantics |
| --- | --- | --- |
| Streaming vector length | `T.sme.lanes(bits)` | Number of elements in one streaming vector. |
| Predicate | `predicate(bits, count=..., group=...)` | An element mask or a two/four-vector count predicate. Omit count to activate all lanes. |
| Streaming vectors | `load`, `store`, `prefetch`, `dup`, `dup4`, `join`, `get`, `ext` | Operands stay in compiler-managed sizeless local bindings. Use indexed buffers for memory operands. |
| ZA tile | `ZATile(index, dtype)` | A view of existing storage with `clear`, `load`, `store` and `mopa`. Transfers accept row and column counts and optional transpose. |
| ZA array and slices | `zero`, `load_array`, `store_array`, `load_slice`, `store_slice`, `read_slice`, `write_slice`, `read`, `write` | Whole-array vector transfers, single predicated slices, and groups of two or four horizontal or vertical slices. |
| Accumulation | `mopa`, `bmopa`, `add_vector`, `mla`, `dot`, `add_group`, `add_write`, `read_group`, `write_group` | Predicated and binary outer products, integer row and column adds, and SME2 vector-group accumulators. |
| Lookup table | `load_zt`, `store_zt`, `zero_zt`, `lookup` | One 64-byte ZT0 with 2-bit or 4-bit indices. |

All operation names in the table belong to `T.sme`. The physical views of
ZA alias. For example, four FP32 tiles coexist and also share storage with
the FP32 vector groups. Creating a view does not clear it. Clear a view
before accumulation or load initial values. Use `zero()` to clear all ZA.
Tile numbers, lanes and group sizes are compile-time constants. A slice index
may be dynamic. The caller must supply contiguous elements and enough memory
for every active lane. Provide predicates at edges. Scalar accesses do not
describe the full reach of vector instructions to the bounds checker.

For a widening operation, `dtype` describes the first input vector and
`acc_bits` selects the accumulator width. A `ZATile` supplies its own width.
Pass `mixed=True` for signed times unsigned or unsigned times signed byte
products. Grouped `mla` and `dot` accept a vector, a matching tuple with
`pairwise=True`, or an indexed vector with `lane=i`. Vertical dot products
use `vertical=True` with an indexed vector. For four vectors of byte lookup
results and four-bit indices, pass an index pair and lane zero.

Optional extensions depend on both hardware and compiler support.
Apple Clang on the test machine rejects native FP64 outer products,
INT16-to-INT64 outer products, FP16-to-FP16 outer products and SME2.1
instructions with the default native flags. Those extensions were not
tested on hardware. The host check tests the requested base SME level only.

For additional ACLE operations use `T.sme.acle("sv...", *args, result=..., version=...)`.
Use `result="void"` for effects, the default handle for sizeless locals,
or the exact scalar dtype for scalar results. Use `T.access_ptr` for pointers.
Specify `version=2` for SME2. This escape hatch passes the identifier and
operands to the Arm compiler. Signature, streaming compatibility and optional
subextension checks depend on that compiler. It does not emulate hardware.
The wrappers and tests cover a subset of all ACLE overloads.

### Matrix multiplication

`T.gemm` selects MOPA for contiguous inner dimensions on rank-two panels.
FP32, FP16 and BF16 accumulate into FP32. Signed and unsigned byte inputs
of matching type accumulate into INT32. SME2 also supports signed and
unsigned 16-bit inputs of matching type with INT32 accumulation. The lowering handles transpose,
region offsets, clear versus accumulate, predicated edges, and zero padding
of odd K groups. K-major FP32 panels can be read directly. Other layouts
are packed into bounded local storage. Calls needing over 128 KiB of packing
scratch or unsupported formats use the CPU scalar implementation where
available. Block large matrices with the usual TileLang grid and K loop.
The current MOPA lowering uses ZA tile 0. Avoid keeping a live accumulator
in that tile across a GEMM.

[linear_int4.py](linear_int4.py) uses ZT0 to decode pairs of 4-bit codes and
accumulate a projection in FP32. It expects a K-major activation panel,
a 16-entry FP32 codebook and packed weights in low-nibble-first order.
It targets 16 FP32 lanes, with M and N divisible by 16.

### ZAStencil

[zastencil.py](zastencil.py) generates all ten FP32 stencils. The kernel is
independent of the ZAStencil repository. The comparison utility alone uses
the original source. To run the radius-three box from the repository root, use

```python
import torch
import tilelang
from examples.arm_sme.zastencil import pack, shapes, stencil

kind, r, n = "box", 3, 512
src_shape, _, dst_shape = shapes(kind, r, n)
src = torch.rand(src_shape)
dst = torch.zeros(dst_shape)
weights = pack(kind, r, n, torch.randn(49))
kernel = tilelang.compile(stencil(kind, r, n), target="sme2")
kernel(src, weights, dst)
print(kernel.get_kernel_source())
```

The square interior side must be a positive multiple of 256. Both kernels
expect a radius-wide input halo. Stars use a row pitch rounded to 16 floats
and write only the interior of an equally shaped output. Box outputs are
compact. Use distinct buffers. Star coefficients run north to south in
row-major nonzero order, including the entire central row. Boxes use
row-major weights. Repack whenever the weights or selected schedule change.

| Shape | Cache-resident path | Beyond 16 MiB for two grids |
| --- | --- | --- |
| Star 1–3 | Direct MLA | Direct MLA |
| Star 4–5 | Transpose and MOPA | Direct MLA |
| Box 1 | Direct MLA | Direct MLA |
| Box 2 | Half-tile ring | Direct MLA |
| Box 3 | Half-tile ring below 2048² | Dense MOPA from 2048² |
| Box 4–5 | Dense MOPA | Dense MOPA |

Large grids use prefetch and non-temporal writeback. The five- and nine-point stars
also use grouped non-temporal stores on small grids. Shifted loads use
predicated tails. The transposed path keeps a private scratch panel.
The specialized schedules check for 512-bit SVL before accessing data.

## Benchmark

Place the reference checkout at `../ZAStencil` or pass `--reference PATH`.
The macOS benchmark builds a separate library containing the original C
program and a timing loop. Its only link to the generated kernel is a
function pointer to the compiled Cython adapter entry. Both sides share
buffers, data, clock and QoS. The measurement excludes compilation, input
generation, coefficient packing, correctness checks and Python dispatch.
Results compare steady-state single-thread kernel throughput.

```sh
python examples/arm_sme/benchmark.py --sizes 256 512 1024 2048 4096 8192 --repeats 7 --window 0.25
```

Each ratio divides median native time by median TileLang time. A ratio
above one favors TileLang. See [M4 Max measurements](results.md).

### Parallel SME tasks

For independent invocations, pass `main.with_attr("tl.sme_parallel", "task")`
to `tilelang.compile`, with `task: T.int32` in the signature. The Python caller
passes a positive task count. Each invocation receives one zero-based task
index and its own ZA state. Partition writes into disjoint ranges and avoid
dependencies between tasks. On Apple systems the host wrapper uses synchronous
Grand Central Dispatch outside the streaming function for counts above one.
Other hosts run the same loop serially. The call returns a nonzero status if
any task fails. Unannotated functions keep their usual launch behavior.
See the [projection kernels](qwen4/mopa.py) for a worked example.

### Qwen4 text generation

[Qwen4-35B-A3B-FP8](qwen4/README.md) runs the Transformers text model with TileLang SME2
kernels for routed experts, selected BF16 projections and gated delta attention.
It includes a batch-one CLI, small correctness tests and a CPU benchmark.

The [MOPA benchmark](qwen4/MOPA.md) includes packed GEMMs, full-model timing and operator profiles.
