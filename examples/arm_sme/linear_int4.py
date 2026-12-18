"""Weight-only 4-bit projection with a 16-entry FP32 codebook in ZT0."""

import torch

import tilelang
from tilelang.arm_sme import language as T


def linear(m, n, k):
    """Compute X @ W from K-major activation panels and packed code indices."""
    if min(m, n, k) <= 0 or m % 16 or n % 16:
        raise ValueError("Expected positive sizes with m and n divisible by 16")

    @T.prim_func
    def main(
        X: T.Tensor((k, m), T.float32),
        W: T.Tensor((k, n // 2), T.uint8),
        Table: T.Tensor((16,), T.float32),
        Y: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(1):
            if T.sme.lanes() != 16:
                T.evaluate(T.ret(-1))
            acc = T.sme.ZATile(0)
            T.sme.load_zt(Table[0])
            pg = T.sme.predicate()
            eight_bytes = T.sme.predicate(8, count=8)
            for i, j in T.grid(m // 16, n // 16):
                acc.clear()
                for p in T.serial(k):
                    x = T.sme.load(X[p, i * 16], pg)
                    indices = T.sme.load(W[p, j * 8], eight_bytes)
                    w = T.sme.lookup(indices, 0)
                    acc.mopa(pg, pg, x, w)
                acc.store(Y[i * 16, j * 16])

    return main


def check():
    torch.manual_seed(42)
    m, n, k = 32, 128, 256
    x = torch.randn(m, k)
    table = torch.randn(16)
    codes = torch.randint(16, (k, n), dtype=torch.uint8)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    kernel = tilelang.compile(linear(m, n, k), target="sme2", out_idx=[3])
    y = kernel(x.T.contiguous(), packed, table)
    torch.testing.assert_close(y, x @ table[codes.long()], atol=5e-5, rtol=1e-4)


if __name__ == "__main__":
    check()
    print("INT4 projection passed")
