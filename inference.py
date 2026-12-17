"""Generate samples from a saved names or Bible model."""

import argparse
import gc
import json
import math
import random
import sys
from pathlib import Path

from llm import Linear, Module, TransformerLM, SwiGLU


def load_weights(path):
    checkpoint = json.loads(Path(path).read_text())
    config = checkpoint["config"]
    model = TransformerLM(**config)
    # Older checkpoints predate the architecture label and use SwiGLU.
    if checkpoint.get("feedforward", "swiglu") == "swiglu":
        for block in model.layers:
            block.ff = SwiGLU(config["d_model"], config["d_ff"])
    for parameter, value in zip(
        model.parameters(), checkpoint["parameters"], strict=True
    ):
        parameter.data = value
    return model, checkpoint["chars"], config["max_seq_len"]


def generate(model, chars, max_tokens, count=20, prompt=""):
    samples = []
    for _ in range(count):
        ids = [0] + [chars.index(c) for c in prompt.lower()]
        for _ in range(max_tokens):
            row = model(ids)[-1]
            maximum = max(v.data for v in row)
            weights = [math.exp(v.data - maximum) for v in row]
            token = random.choices(range(len(chars)), weights=weights)[0]
            del row
            gc.collect()
            if token == 0:
                break
            ids.append(token)
        samples.append("".join(chars[i] for i in ids[1:]))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="Path to model.json or final_model.json"
    )
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="", help="Character prefix, e.g. mar")
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args()
    model, chars, max_seq_len = load_weights(args.path)
    random.seed(args.seed)
    available = max_seq_len - 1 - len(args.prompt.lower())
    max_tokens = (
        min(args.max_tokens, available) if args.max_tokens is not None else available
    )
    print(
        f"Model loaded. Generating {args.samples} samples...",
        file=sys.stderr,
        flush=True,
    )
    for _ in range(args.samples):
        print(
            generate(model, chars, max_tokens, count=1, prompt=args.prompt)[0],
            flush=True,
        )
