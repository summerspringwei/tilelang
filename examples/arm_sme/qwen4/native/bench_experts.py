"""Rotate eight-expert batches across a working set much larger than cache."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import random

import torch
from .experts import grouped_experts, pack_widening
from ..mopa import pack_experts
from ..decode import expert_gemv
from ..fused.pointwise import words, packed_swiglu
from ..fused.moe import gather
from ..kernels import require_sme


@torch.inference_mode()
def sweep(rounds):
    e, h, d, top = 128, 2048, 512, 8

    def weights(n, k):
        raw = torch.randint(-126, 127, (e, n, k), dtype=torch.int8)
        raw.masked_fill_(raw == -1, 0)
        return (pack_experts(raw), pack_widening(raw)), torch.rand(e, n // 128, k // 128) * 0.001

    gate, sg = weights(d * 2, h)
    down, sd = weights(h, d)
    x = words(torch.randn(1, h).bfloat16())
    y = torch.empty(top, h)
    routes = torch.randperm(e, dtype=torch.int32).view(-1, top).unbind()
    a = torch.empty(top, h, dtype=torch.uint16)
    indices = torch.zeros(top, dtype=torch.int32)
    pair = torch.empty(top, d * 2)
    act = torch.empty(top, d, dtype=torch.uint16)
    get = gather(h, True)
    sw = packed_swiglu(d, True, False)
    variants = {}

    def split(w):
        up = expert_gemv(e, d * 2, h, w, 16)
        dn = expert_gemv(e, h, d, w, 16)

        def call(ids):
            get(x, indices, a)
            up(a, gate[0], sg, ids, pair, w)
            sw(pair, act)
            dn(act, down[0], sd, ids, y, w)

        return call

    def combined(w, mla, pf, depth):
        f = grouped_experts(e, top, h, d, w, pf, widen=mla, depth=depth)
        return lambda ids: f(x, gate[int(mla)], sg, down[int(mla)], sd, ids, y, w)

    for w in (2, 4, 8, 1):
        variants[f"split-{w}"] = split(w)
        for mla in (False, True):
            for pf, depth in ((0, 4), (16, 4), (64, 4), (16, 2)):
                label = "mla" if mla else "dot"
                variants[f"{label}-{w}-pf{pf}-pipe{depth}"] = combined(w, mla, pf, depth)
    refs = []
    results = {}
    for name, fn in variants.items():
        max_error = 0.0
        max_relative_l2 = 0.0
        for i, ids in enumerate(routes):
            fn(ids)
            if name == "split-2":
                refs.append(y.clone())
            if name.startswith("mla"):
                # Widening MLA sums individual products. A BF16 boundary at
                # SwiGLU can change every down-projected value of a route.
                relative = ((y - refs[i]).norm(dim=1) / refs[i].norm(dim=1)).max().item()
                if not relative < 0.005:
                    raise ValueError(f"{name} relative L2 error {relative}")
                max_relative_l2 = max(max_relative_l2, relative)
            else:
                torch.testing.assert_close(y, refs[i], atol=0, rtol=0)
            max_error = max(max_error, (y - refs[i]).abs().max().item())
        results[name] = dict(max_abs_error=max_error, max_relative_l2=max_relative_l2, samples_us=[])
    order = list(variants)
    rng = random.Random(9)
    for _ in range(rounds):
        rng.shuffle(order)
        for name in order:
            fn = variants[name]
            start = perf_counter_ns()
            for ids in routes:
                fn(ids)
            us = (perf_counter_ns() - start) / len(routes) / 1000
            results[name]["samples_us"].append(us)
    for row in results.values():
        row["median_us"] = median(row["samples_us"])
        row["weight_GB_s"] = top * 3 * h * d / row["median_us"] / 1000
    return dict(experts=e, top=top, hidden=h, intermediate=d, bytes_per_call=top * 3 * h * d, rounds=rounds, variants=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(7)
    require_sme()
    result = sweep(11)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for name, v in sorted(result["variants"].items(), key=lambda item: item[1]["median_us"]):
        print(name, round(v["median_us"], 2), round(v["weight_GB_s"], 2))


if __name__ == "__main__":
    main()
