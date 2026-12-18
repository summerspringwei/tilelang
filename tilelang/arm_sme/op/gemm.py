"""Vector-length agnostic widening outer-product GEMM for the serial CPU grid."""

from tilelang.arm_sme import language as T
from tilelang.arm_sme.target import is_sme
from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.tileop.gemm.registry import register_gemm_impl


class GemmSME(GemmBase):
    def infer_layout(self, target, thread_nums):
        return {}

    def lower(self, layout_map, target, thread_bounds, thread_index, mbar_phase_expr=None):
        M, N, K = self.M, self.N, self.K
        A, B, C = self.A, self.B, self.C
        ai, aj = (axis.min for axis in self.ARegion.region)
        bi, bj = (axis.min for axis in self.BRegion.region)
        ci, cj = (axis.min for axis in self.CRegion.region)
        ta, tb, clear = self.trans_A, self.trans_B, self.clear_accum

        pack = 32 // A.dtype.bits
        groups = (K + pack - 1) // pack
        direct_a, direct_b = pack == 1 and ta, pack == 1 and not tb

        @T.prim_func
        def _gemm_sme() -> None:
            # Consecutive lanes within a widened element share an output
            # coordinate. Pad only K, and predicate partial M and N tiles.
            if not direct_a:
                lhs = T.alloc_local((groups, M, pack), A.dtype)
                for i, k in T.grid(M, groups * pack):
                    if k < K:
                        lhs[k // pack, i, k % pack] = A[ai + (k if ta else i), aj + (i if ta else k)]
                    else:
                        lhs[k // pack, i, k % pack] = 0
            if not direct_b:
                rhs = T.alloc_local((groups, N, pack), B.dtype)
                for j, k in T.grid(N, groups * pack):
                    if k < K:
                        rhs[k // pack, j, k % pack] = B[bi + (j if tb else k), bj + (k if tb else j)]
                    else:
                        rhs[k // pack, j, k % pack] = 0
            acc = T.sme.ZATile(0, C.dtype)
            size = T.cast(T.sme.lanes(), "int32")
            for y, x in T.grid(T.ceildiv(M, size), T.ceildiv(N, size)):
                m = y * size
                n = x * size
                rows = T.sme.predicate(32 // pack, count=(M - m) * pack)
                columns = T.sme.predicate(32 // pack, count=(N - n) * pack)
                acc.clear()
                if not clear:
                    acc.load(C[ci + m, cj + n], M - m, N - n)
                for k in T.serial(groups):
                    a = T.sme.load(A[ai + k, aj + m] if direct_a else lhs[k, m, 0], rows)
                    b = T.sme.load(B[bi + k, bj + n] if direct_b else rhs[k, n, 0], columns)
                    acc.mopa(rows, columns, a, b, A.dtype)
                acc.store(C[ci + m, cj + n], M - m, N - n)

        return _gemm_sme


register_gemm_impl("arm_sme.mopa", "arm_sme.mopa", is_sme, GemmSME)
