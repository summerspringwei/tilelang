"""512-bit streaming vector helpers. BF16 buffers use uint16 views for widening loads."""

from tilelang.arm_sme import language as T

s = T.sme
op = s.acle


def read(x, pg):
    v = op("svld1uh_u32", pg, T.access_ptr(x, "r"))
    return op("svreinterpret_f32_u32", op("svlsl_n_u32_x", pg, v, 16))


def store(y, v, pg):
    half = op("svcvt_bf16_f32_x", pg, v)
    op("svst1h_u32", pg, T.access_ptr(y, "w"), op("svreinterpret_u32_bf16", half), result="void")


def rounded(v, pg):
    return op("svreinterpret_f32_u32", op("svlsl_n_u32_x", pg, op("svreinterpret_u32_bf16", op("svcvt_bf16_f32_x", pg, v)), 16))


def mul(a, b, pg):
    return op("svmul_f32_x", pg, a, b)


def scale(a, b, pg):
    return op("svmul_n_f32_x", pg, a, b)


def add(a, b, pg):
    return op("svadd_f32_x", pg, a, b)


def total(a, pg):
    return op("svaddv_f32", pg, a, result="float32")


def exponential(x, pg):
    """Range-reduced exp for softmax and sigmoid. Keep the exponent normal."""
    x = op("svmin_n_f32_x", pg, op("svmax_n_f32_x", pg, x, -80.0), 80.0)
    n = op("svrintn_f32_x", pg, scale(x, 1.4426950408889634, pg))
    r = op("svmls_n_f32_x", pg, x, n, 0.693145751953125)
    r = op("svmls_n_f32_x", pg, r, n, 1.4286068203094172e-6)
    power = op("svadd_n_s32_x", pg, op("svcvt_s32_f32_x", pg, n), 127)
    power = op("svreinterpret_f32_s32", op("svlsl_n_s32_x", pg, power, 23))
    p = s.dup(1.0 / 720)
    for c in (1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0):
        p = op("svmla_f32_x", pg, s.dup(c), p, r)
    return mul(p, power, pg)


def sigmoid(v, pg):
    e = exponential(op("svneg_f32_x", pg, v), pg)
    return op("svdiv_f32_x", pg, s.dup(1.0), op("svadd_n_f32_x", pg, e, 1.0))


def silu(v, pg):
    return mul(v, sigmoid(v, pg), pg)


def norm(x, i, width, pg):
    # Each lane sums one column of the row before the horizontal reduction.
    s.zero()
    if width % 64:
        raise ValueError("RMS normalization requires complete 64-element groups")
    with T.serial(width // 64) as j:
        v = s.join(*(read(x[i, 64 * j + 16 * l], pg) for l in range(4)))
        s.mla(0, v, v, pairwise=True)
    return group_sum(s.read_group(0), pg)


def group_sum(group, pg):
    a, b, c, d = (s.get(group, i) for i in range(4))
    return total(add(add(a, b, pg), add(c, d, pg), pg), pg)
