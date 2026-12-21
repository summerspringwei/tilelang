"""Record explicit TileLang calls during a one-row, shape-only model pass."""

from contextvars import ContextVar

current = ContextVar("qwen4_decode_program", default=None)


def launch(label, kernel, *args):
    plan = current.get()
    if plan is None:
        kernel(*args)
    else:
        plan.add(label, kernel, *args)
