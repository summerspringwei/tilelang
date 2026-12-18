"""Paired single-core timing against a sibling ZAStencil checkout on macOS."""

import argparse
import ctypes
import statistics
import subprocess
import tempfile
from pathlib import Path

import torch

import tilelang
from zastencil import pack, schedule, shapes, stencil

HERE = Path(__file__).resolve().parent


def reference(path, kind, radius, tmp):
    src = path / "src" / f"{kind}2d_r{radius}_fp32.c"
    dylib = tmp / f"{kind}{radius}.dylib"
    flags = ["-DSTAR"] if kind == "star" else []
    subprocess.run(
        [
            "clang",
            "-O3",
            "-march=native+sme2",
            "-dynamiclib",
            *flags,
            f'-DZAS_PROGRAM="{src.resolve()}"',
            str(HERE / "compare.c"),
            "-o",
            str(dylib),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(dylib))
    lib.prepare.argtypes = [ctypes.c_void_p]
    lib.prepare.restype = None
    lib.measure.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_double]
    lib.measure.restype = ctypes.c_double
    return lib


def compare(lib, kind, r, n, repeats, window):
    shape, _, out = shapes(kind, r, n)
    count = 4 * r + 1 if kind == "star" else (2 * r + 1) ** 2
    weights = torch.randn(count)
    packed = pack(kind, r, n, weights)
    # Original C kernels assume extra readable space at the end.
    src = torch.rand(shape[0] + 8, shape[1])[: shape[0]]
    dst = torch.zeros(out)
    kernel = tilelang.compile(stencil(kind, r, n), target="sme2")
    kernel(src, packed, dst)
    lib.prepare(weights.data_ptr())

    def measure(jit, period):
        call = kernel.adapter.lib.call if jit else None
        coeff = packed if jit else weights
        elapsed = lib.measure(call, src.data_ptr(), coeff.data_ptr(), dst.data_ptr(), n, shape[1], period)
        if elapsed < 0:
            raise RuntimeError("ZAStencil requires a 512-bit streaming vector length")
        return elapsed

    actual = dst.clone()
    dst.zero_()
    measure(False, 0)
    torch.testing.assert_close(actual, dst, atol=5e-5, rtol=1e-5, equal_nan=False)
    del actual
    times = [[], []]
    for jit in (False, True):
        measure(jit, min(window, 0.03))
    for i in range(repeats):
        for jit in (True, False) if i % 2 else (False, True):
            times[jit].append(measure(jit, window))
    native, generated = map(statistics.median, times)
    flops = n * n * 2 * count
    print(
        f"{kind},{r},{n},{schedule(kind, r, n)},{native:.3f},{generated:.3f},{flops / generated / 1e3:.2f},{native / generated:.4f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=HERE.parents[2] / "ZAStencil")
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--radii", type=int, nargs="+", default=range(1, 6))
    parser.add_argument("--kinds", nargs="+", default=["star", "box"], choices=["star", "box"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--window", type=float, default=0.2)
    args = parser.parse_args()
    if args.window <= 0 or args.repeats < 1:
        parser.error("Specify a positive window and repeat count")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    print("kind,radius,n,path,native_us,tilelang_us,tilelang_gflops,throughput_ratio")
    with tempfile.TemporaryDirectory() as tmp:
        for kind in args.kinds:
            for r in args.radii:
                lib = reference(args.reference, kind, r, Path(tmp))
                for n in args.sizes:
                    compare(lib, kind, r, n, args.repeats, args.window)


if __name__ == "__main__":
    main()
