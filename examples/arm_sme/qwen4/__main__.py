"""Run from the TileLang root with python -m examples.arm_sme.qwen4."""

import argparse
from pathlib import Path
import sys
import time

import torch
from .checkpoint import BACKENDS, DEFAULT_MODEL
from .engine import Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--backend", choices=BACKENDS, default="sme-mopa")
    parser.add_argument("--prompt", default="What is the capital of France? Answer in one word.")
    parser.add_argument("--chat", action="store_true", help="Keep the model loaded and chat interactively.")
    parser.add_argument("--reasoning", choices=("off", "low", "high", "xhigh"), default="off")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-dense", action="store_true")
    parser.add_argument("--baseline-decode", action="store_true", help="Use original MOPA decode kernels for comparison.")
    args = parser.parse_args()
    if args.threads < 1 or args.max_new_tokens < 1:
        parser.error("Thread and token counts must be positive")
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    engine = Engine(args.model, args.backend, dense=not args.no_dense, fast_decode=not args.baseline_decode)
    print(f"Loaded {args.backend} in {time.perf_counter() - start:.2f} s", file=sys.stderr)
    history = []
    while True:
        if args.chat:
            try:
                prompt = input("You> ")
            except (EOFError, KeyboardInterrupt):
                break
            if prompt in ("/exit", "/quit"):
                break
            if prompt == "/reset":
                history.clear()
                continue
        else:
            prompt = args.prompt
        history.append({"role": "user", "content": prompt})
        result = engine.generate(history, args.max_new_tokens, args.reasoning, stream=True)
        history.append({"role": "assistant", "content": result.text})
        print(
            f"{result.prompt_tokens} prompt tokens in {result.prefill_s:.3f} s, "
            f"{len(result.ids)} generated tokens, decode {result.decode_rate:.2f} tokens/s",
            file=sys.stderr,
        )
        if not args.chat:
            break


if __name__ == "__main__":
    main()
