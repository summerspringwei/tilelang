"""Explicit Arm SME variants of TVM's C target."""

from __future__ import annotations

from tvm.target import Target

from tilelang.backend.target import TargetLike, register_target_normalizer


def is_sme(target: Target) -> bool:
    return target.kind.name == "c" and any(key in target.keys for key in ("sme", "sme2"))


def _normalize(target: TargetLike):
    if isinstance(target, str) and target.strip() in ("sme", "sme2"):
        return {"kind": "c", "keys": [target.strip(), "cpu"]}
    if isinstance(target, dict) and target.get("kind") in ("sme", "sme2"):
        keys = dict.fromkeys([target["kind"], *target.get("keys", ()), "cpu"])
        return {**target, "kind": "c", "keys": list(keys)}
    return None


register_target_normalizer("arm_sme", _normalize)
