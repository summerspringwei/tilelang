"""Local execution checks, independent of cross-host source generation."""

import ctypes
import hashlib
import platform
import subprocess
import sys
from functools import lru_cache


@lru_cache
def available(version=2):
    if platform.machine().lower() not in ("arm64", "aarch64"):
        return False
    libc = ctypes.CDLL(None)
    if sys.platform == "darwin":
        key = b"hw.optional.arm.FEAT_SME2" if version == 2 else b"hw.optional.arm.FEAT_SME"
        value = ctypes.c_int()
        length = ctypes.c_size_t(ctypes.sizeof(value))
        return libc.sysctlbyname(key, ctypes.byref(value), ctypes.byref(length), None, 0) == 0 and bool(value.value)
    if sys.platform.startswith("linux") and hasattr(libc, "getauxval"):
        libc.getauxval.restype = ctypes.c_ulong
        # AT_HWCAP2, HWCAP2_SME and HWCAP2_SME2 from asm/hwcap.h.
        return bool(libc.getauxval(26) & (1 << (37 if version == 2 else 23)))
    return False


def compile_flags(target):
    version = 2 if "sme2" in target.keys else 1
    if not available(version):
        raise RuntimeError(f"This host cannot execute Arm SME{version} kernels. Use tilelang.lower for source generation.")
    return ["-O3", "-march=native+sme2" if version == 2 else "-march=native+sme"]


@lru_cache
def _fingerprint(compiler):
    # -march=native may select different features on hosts sharing a cache.
    # Include the compiler's exact predefined macros in the cache identity.
    output = subprocess.check_output([compiler, "-march=native", "-dM", "-E", "-x", "c++", "-"], input=b"")
    return hashlib.sha256(output).hexdigest()


def toolchain_stamp():
    from tilelang.contrib.cc import get_cplus_compiler

    compiler = get_cplus_compiler()
    if compiler is None:
        raise RuntimeError("Arm SME execution requires a C++ compiler with arm_sme.h. Set CXX to clang++.")
    return {"cxx": compiler, "native": _fingerprint(compiler), "sme2": str(available(2)), "sme": str(available(1))}
