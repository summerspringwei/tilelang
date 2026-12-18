"""ZAStencil for the M4's 512-bit SVL. Python loops specialize the radius.

T.serial builds run-time loops. Each helper emits TileLang IR into the
enclosing kernel. All paths use the same input, packed weights, output ABI.
"""

import torch

from tilelang.arm_sme import language as T
from tilelang.arm_sme.language import sme as S


def schedule(kind, radius, n):
    if kind not in ("star", "box") or radius not in range(1, 6):
        raise ValueError("Expected star or box and radius 1 through 5")
    if n <= 0 or n % 256:
        raise ValueError("ZAStencil requires a positive multiple of 256")
    beyond_l2 = 2 * n * n * 4 > 16 * 1024**2
    if kind == "star":
        return "direct" if radius <= 3 or beyond_l2 else "transpose"
    if radius == 1 or (radius == 2 and beyond_l2):
        return "direct"
    return "ring" if radius <= 3 and n < 2048 else "dense"


def shapes(kind, r, n):
    path = schedule(kind, r, n)
    width = n + 2 * r
    if kind == "star":
        stride = (width + 15) // 16 * 16
        return (width, stride), (4 * r + 1 if path == "direct" else 128,), (width, stride)
    return (width, width), ((2 * r + 1) ** 2 if path == "direct" else (2 * r + 1) * 64,), (n, n)


def _vertical(r, dy):
    return dy + r if dy < 0 else 2 * r if dy == 0 else 3 * r + dy


def pack(kind, r, n, weights):
    """Pack once per coefficient change, outside the timed kernel."""
    path = schedule(kind, r, n)
    width = 2 * r + 1
    weights = torch.as_tensor(weights, dtype=torch.float32, device="cpu").flatten().contiguous()
    if weights.numel() != (4 * r + 1 if kind == "star" else width**2):
        raise ValueError("Incorrect coefficient count")
    if path == "direct":
        return weights
    packed = torch.zeros(shapes(kind, r, n)[1], dtype=torch.float32)
    # For input row p and output lane o the desired weight is at base-p+o.
    base = 15 + 2 * r
    for i in range(width):
        if kind == "star":
            packed[base - i] = weights[_vertical(r, i - r)]
            if i != r:
                packed[64 + base - i] = weights[r + i]
        else:
            packed[base - i :: 64] = weights[i * width : (i + 1) * width]
    return packed


def _split(v):
    return [S.get(v, j) for j in range(4)]


def _shift(lanes, distance):
    return [S.ext(lanes[j], lanes[j + 1], distance) for j in range(4)]


def _prefetch(src, row, col, pg, offsets):
    # Clamp the lookahead to keep even speculative addresses in the buffer.
    ahead = T.min(row + 16, src.shape[0] - 1)
    for offset in offsets:
        S.prefetch(src[ahead, col + offset], pg)


def _direct(kind, r, n, src, weights, dst, pg, vc):
    star = kind == "star"
    origin = r if star else 0
    large = n >= 2048
    if star:
        tail = S.predicate(count=r)
        if r >= 4:
            coeff = [S.dup4(*[weights[i + j] if i + j <= 4 * r else 0.0 for j in range(4)]) for i in range(0, 4 * r + 1, 4)]
        else:
            coeff = [S.dup(weights[i]) for i in range(4 * r + 1)]

    def apply(index, value, k):
        if r >= 4:
            S.mla(index, value, coeff[k // 4], lane=k % 4)
        else:
            S.mla(index, value, coeff[k])

    with T.serial(n // 4) as by, T.serial(n // 256) as bx:
        y, x = by * 4, bx * 256
        S.zero()
        # Input-row-centric accumulation. A vertical load can feed four rows.
        for p in range(4 + 2 * r):
            rows = range(max(0, p - 2 * r), min(p + 1, 4))
            if star:
                center = p - r
                if large and 0 <= center < 4:
                    _prefetch(src, y + r, x + r + center * 64, pg, (0, 32))
                with T.serial(4) as c:
                    col = x + r + c * 64
                    v = S.load(src[y + p, col], vc, 4)
                    for row in rows:
                        apply(4 * row + c, v, _vertical(r, center - row))
                    if 0 <= center < 4:
                        lanes = _split(v) + [S.load(src[y + p, col + 64], tail)]
                        for d in range(1, r + 1):
                            left = S.load(src[y + p, col - d], vc, 4)
                            right = S.join(*_shift(lanes, d))
                            apply(4 * center + c, left, 2 * r - d)
                            apply(4 * center + c, right, 2 * r + d)
            else:
                if large:
                    _prefetch(src, y + p, x, pg, (0, 64, 128, 192))
                with T.serial(2 * r + 1) as j:
                    values = [S.load(src[y + p, x + j + 64 * c], vc, 4) for c in range(4)]
                    for row in rows:
                        w = S.dup(weights[(p - row) * (2 * r + 1) + j])
                        for c in range(4):
                            S.mla(4 * row + c, values[c], w)

        # The five- and nine-point stars are bandwidth-bound even inside L2 on M4.
        # Write four contiguous vectors per group to avoid sixteen stores.
        if large or (star and r <= 2):
            for row in range(4):
                for c in range(4):
                    S.store(dst[y + origin + row, x + origin + 64 * c], vc, S.read_group(row * 4 + c), 4, streaming=True)
        else:
            with T.serial(4) as row:
                for c in range(4):
                    for j in range(4):
                        S.store_slice(c, row + 4 * j, pg, dst[y + origin + row, x + origin + 64 * c + 16 * j])


def _write_tiles(dst, y, x, pg, vc, *, streaming=False, half=None):
    if streaming:
        with T.serial(4) as q:
            tiles = [_split(S.read(t, 4 * q)) for t in range(4)]
            for i in range(4):
                S.store(dst[y + 4 * q + i, x], vc, S.join(*(tile[i] for tile in tiles)), 4, streaming=True)
    else:
        with T.serial(16 if half is None else 8) as i:
            for t in range(4):
                S.store_slice(t, i if half is None else i + half, pg, dst[y + i, x + 16 * t])


def _box(r, n, src, weights, dst, pg, vc, ring):
    tail = S.predicate(count=r)

    def update(row, col, p, rotate=False):
        def outer(j, values):
            w = S.load(weights[64 * j + 15 + 2 * r - p], pg)
            if rotate:
                w = S.ext(w, w, 8)
            for t in range(4):
                S.mopa(t, pg, pg, w, values[t])

        if n >= 2048:
            _prefetch(src, row, col, pg, (0, 32, 64))
        lanes = _split(S.load(src[row, col + r], vc, 4)) + [S.load(src[row, col + r + 64], tail)]
        outer(r, lanes)
        for d in range(1, r + 1):
            left = _split(S.load(src[row, col + r - d], vc, 4))
            right = _shift(lanes, d)
            outer(r - d, left)
            outer(r + d, right)

    if not ring:
        with T.serial(n // 16) as by, T.serial(n // 64) as bx:
            S.zero()
            with T.serial(16 + 2 * r) as p:
                update(16 * by + p, 64 * bx, p)
            _write_tiles(dst, 16 * by, 64 * bx, pg, vc, streaming=n >= 2048)
        return

    z = S.dup(0.0)
    zeros = S.join(z, z, z, z)

    def drain(y, x, half):
        _write_tiles(dst, y, x, pg, vc, half=half)
        for t in range(4):
            S.write(t, half, zeros)
            S.write(t, half + 4, zeros)

    with T.serial(n // 64) as bx:
        x = bx * 64
        S.zero()
        with T.serial(16) as p:
            update(p, x, p)
        drain(0, x, 0)
        # The two halves alternate. Rotate weight vectors only for the upper
        # half so unfinished rows survive across successive input bands.
        with T.serial(n // 16 - 1) as block:
            y = 16 + 16 * block
            with T.serial(8) as p:
                update(y + p, x, p + 8, True)
            drain(y - 8, x, 8)
            with T.serial(8) as p:
                update(y + 8 + p, x, p + 8)
            drain(y, x, 0)
        with T.serial(2 * r) as p:
            update(n + p, x, p + 8, True)
        _write_tiles(dst, n - 8, x, pg, vc, half=8)


def _star_mopa(r, n, src, weights, dst, pg, vc, trans):
    total = 16 + 2 * r
    tail = S.predicate(count=2 * r)

    def transpose4(t, row, col, i, pred):
        v = [S.load(src[row + j, col], pred) for j in range(4)]
        S.write(t, i, S.join(*v))

    # Apple Clang fully unrolls these short loops at -O3, spilling many
    # addresses. Preserve the small transpose loop bodies.
    compact = {"pragma_unroll_factor": 1}
    with T.serial(n // 64) as by, T.serial(n // 64) as bx:
        y, x = by * 64, bx * 64
        # Each 16-row group is stored column-major in private scratch.
        with T.serial(4, annotations=compact) as g:
            with T.serial(4, annotations=compact) as q:
                for t in range(4):
                    transpose4(t, y + r + 16 * g + 4 * q, x + 16 * t, 4 * q, pg)
            with T.serial(4, annotations=compact) as q:
                for t in range(4):
                    S.store(trans[g, 16 * t + 4 * q, 0], vc, S.read(t, 4 * q, vertical=True), 4)
        # Use the four tiles for the four groups of tail columns.
        with T.serial(4, annotations=compact) as q:
            for t in range(4):
                transpose4(t, y + r + 16 * t + 4 * q, x + 64, 4 * q, tail)
        for i in range(0, 2 * r, 4):
            for t in range(4):
                S.store(trans[t, 64 + i, 0], vc, S.read(t, i, vertical=True), 4)

        with T.serial(4) as g:
            row = y + 16 * g
            S.zero()
            # Vertical and horizontal products use opposite operand orders.
            for horizontal in (False, True):
                base = (64 if horizontal else 0) + 15 + 2 * r
                with T.serial(total // 4) as q:
                    w = [S.load(weights[base - 4 * q - j], pg) for j in range(4)]
                    if horizontal:
                        data = [_split(S.load(trans[g, 16 * t + 4 * q, 0], vc, 4)) for t in range(4)]
                        for j in range(4):
                            for t in range(4):
                                S.mopa(t, pg, pg, data[t][j], w[j])
                    else:
                        for j in range(4):
                            v = _split(S.load(src[row + 4 * q + j, x + r], vc, 4))
                            for t in range(4):
                                S.mopa(t, pg, pg, w[j], v[t])
                for p in range(total // 4 * 4, total):
                    w = S.load(weights[base - p], pg)
                    if horizontal:
                        for t in range(4):
                            S.mopa(t, pg, pg, S.load(trans[g, 16 * t + p, 0], pg), w)
                    else:
                        v = _split(S.load(src[row + p, x + r], vc, 4))
                        for t in range(4):
                            S.mopa(t, pg, pg, w, v[t])
            _write_tiles(dst, row + r, x + r, pg, vc)


def stencil(kind, r, n):
    path = schedule(kind, r, n)
    input_shape, packed_shape, output_shape = shapes(kind, r, n)

    @T.prim_func
    def main(
        src: T.Tensor(input_shape, T.float32),
        weights: T.Tensor(packed_shape, T.float32),
        dst: T.Tensor(output_shape, T.float32),
    ):
        with T.Kernel(1):
            if T.sme.lanes() != 16:
                T.evaluate(T.ret(-1))
            pg = T.sme.predicate()
            vc = T.sme.predicate(group=4)
            if path == "direct":
                _direct(kind, r, n, src, weights, dst, pg, vc)
            elif path == "transpose":
                trans = T.alloc_local((4, 80, 16), T.float32)
                _star_mopa(r, n, src, weights, dst, pg, vc, trans)
            else:
                _box(r, n, src, weights, dst, pg, vc, path == "ring")

    return main
