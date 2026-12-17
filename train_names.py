"""Small character LM on US first names (default) or any splits file.

A splits file may include "chars"; its first entry marks the start and end of
each example. Without it, the names vocabulary with "." as the boundary is used.
"""

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

from names_dataset import NameDataset
from llm import (
    AdamW,
    TransformerLM,
    cross_entropy,
    gradient_clipping,
    learning_rate_schedule,
)


def main(
    steps,
    d_model,
    d_ff,
    layers,
    run,
    splits_file=None,
    tokens_per_parameter=0,
    tokens=None,
    eval_every=None,
):
    random.seed(42)
    # Collect temporary graphs between examples instead of during graph construction.
    gc.disable()
    output = Path(__file__).parent / run
    output.mkdir(exist_ok=True)
    split_path = (
        Path(splits_file)
        if splits_file
        else Path(__file__).parent / "names_run" / "splits.json"
    )
    if split_path.exists():
        splits = json.loads(split_path.read_text())
    else:
        print("Loading first names...", flush=True)
        nd = NameDataset(load_last_names=False)
        top = nd.get_top_names(n=500, country_alpha2="US")["US"]
        names = sorted(
            {
                name.lower()
                for group in top.values()
                for name in group
                if name.isascii() and name.isalpha() and 2 <= len(name) <= 12
            }
        )
        del nd
        random.shuffle(names)
        n = len(names)
        splits = {
            "train": names[: int(0.8 * n)],
            "validation": names[int(0.8 * n) : int(0.9 * n)],
            "test": names[int(0.9 * n) :],
        }
    (output / "splits.json").write_text(json.dumps(splits, indent=2) + "\n")
    chars = splits.pop("chars", None) or ["."] + list("abcdefghijklmnopqrstuvwxyz")
    splits = {key: splits[key] for key in ("train", "validation", "test")}
    stoi = {c: i for i, c in enumerate(chars)}
    encoded = {
        key: [[0] + [stoi[c] for c in name] + [0] for name in group]
        for key, group in splits.items()
    }
    d_ff = 4 * d_model if d_ff is None else d_ff
    max_seq_len = max(len(ids) - 1 for group in encoded.values() for ids in group)
    config = dict(
        d_model=d_model,
        d_ff=d_ff,
        num_layers=layers,
        vocab_size=len(chars),
        max_seq_len=max_seq_len,
    )
    model = TransformerLM(**config)
    params = model.parameters()
    token_target = (
        tokens if tokens is not None else round(tokens_per_parameter * len(params))
    )
    optimizer = AdamW(params, lr=0.005 if token_target else 0.01)
    tokens_seen = 0
    best_tokens = 0
    started = time.monotonic()
    seen_names = set()
    training_names = list(encoded["train"])
    random.shuffle(training_names)
    name_index = 0
    corpus_tokens = sum(len(ids) - 1 for ids in training_names)
    print(
        f'Training corpus: {corpus_tokens:,} character targets; token budget: {token_target or "step based"}',
        flush=True,
    )

    def evaluate(examples):
        total_loss = total_tokens = correct = 0
        for ids in examples:
            logits = model(ids[:-1])
            total_loss += cross_entropy(logits, ids[1:]).data * (len(ids) - 1)
            total_tokens += len(ids) - 1
            correct += sum(
                max(range(len(row)), key=lambda j: row[j].data) == target
                for row, target in zip(logits, ids[1:])
            )
            del logits
            gc.collect()
        loss = total_loss / total_tokens
        return dict(
            loss=loss, perplexity=math.exp(loss), accuracy=correct / total_tokens
        )

    print(
        f"Split sizes: { {key: len(group) for key, group in splits.items()} }; parameters: {len(params)}",
        flush=True,
    )
    # Fixed evaluation names allow a direct before/after comparison.
    eval_train = encoded["train"][:100]
    before = {
        key: evaluate(group)
        for key, group in [("train", eval_train), ("validation", encoded["validation"])]
    }
    print("Before:", before, flush=True)
    history = []
    token_history = [0]
    validation_history = []
    best_loss = before["validation"]["loss"]
    best_weights = [p.data for p in params]
    best_step = 0

    def save_weights(weights, step):
        (output / "model.json").write_text(
            json.dumps(
                dict(
                    config=config,
                    feedforward="relu",
                    chars=chars,
                    step=step,
                    tokens_seen=best_tokens,
                    parameters=weights,
                )
            )
            + "\n"
        )

    save_weights(best_weights, best_step)
    for step in range(token_target if token_target else steps):
        if token_target and tokens_seen >= token_target:
            break
        progress = tokens_seen if token_target else step
        horizon = token_target if token_target else steps
        peak_lr = 0.005 if token_target else 0.01
        warmup = max(1, round(0.01 * horizon)) if token_target else 20
        optimizer.lr = learning_rate_schedule(progress, peak_lr, 0.001, warmup, horizon)
        optimizer.zero_grad()
        batch = []
        remaining = token_target - tokens_seen if token_target else float("inf")
        for _ in range(2):
            if remaining == 0:
                break
            if name_index == len(training_names):
                random.shuffle(training_names)
                name_index = 0
            ids = training_names[name_index]
            name_index += 1
            seen_names.add(tuple(ids))
            if len(ids) - 1 > remaining:
                ids = ids[: remaining + 1]
            batch.append(ids)
            remaining -= len(ids) - 1
        batch_tokens = sum(len(ids) - 1 for ids in batch)
        total = 0
        for ids in batch:
            loss = cross_entropy(model(ids[:-1]), ids[1:]) * (
                (len(ids) - 1) / batch_tokens
            )
            loss.backward()
            total += loss.data
            del loss
            gc.collect()
        tokens_seen += batch_tokens
        gradient_clipping(params)
        optimizer.step()
        history.append(total)
        token_history.append(tokens_seen)
        if (step + 1) % 50 == 0:
            rate = tokens_seen / (time.monotonic() - started)
            eta = (token_target - tokens_seen) / rate / 3600 if token_target else 0
            print(
                f'Step {step+1}: loss {sum(history[-50:])/50:.4f}; tokens {tokens_seen:,}/{token_target or "step based"}; ETA {eta:.2f}h',
                flush=True,
            )
        eval_every = eval_every or (1000 if token_target else 250)
        if (step + 1) % eval_every == 0 or (
            tokens_seen >= token_target if token_target else step + 1 == steps
        ):
            metrics = evaluate(encoded["validation"])
            validation_history.append(
                dict(step=step + 1, tokens_seen=tokens_seen, **metrics)
            )
            if metrics["loss"] < best_loss:
                best_loss, best_step = metrics["loss"], step + 1
                best_tokens = tokens_seen
                best_weights = [p.data for p in params]
                save_weights(best_weights, best_step)
            print(
                f"Validation at {step+1}: loss {metrics['loss']:.4f}; best step {best_step}",
                flush=True,
            )
            (output / "progress.json").write_text(
                json.dumps(
                    dict(
                        step=step + 1,
                        tokens_seen=tokens_seen,
                        token_target=token_target,
                        tokens_per_parameter=tokens_seen / len(params),
                        unique_names_seen=len(seen_names),
                        elapsed_seconds=time.monotonic() - started,
                        losses=history,
                        tokens=token_history,
                        validation=validation_history,
                    ),
                    indent=2,
                )
                + "\n"
            )
    (output / "final_model.json").write_text(
        json.dumps(
            dict(
                config=config,
                feedforward="relu",
                chars=chars,
                step=len(history),
                tokens_seen=tokens_seen,
                parameters=[p.data for p in params],
            )
        )
        + "\n"
    )
    for p, value in zip(params, best_weights):
        p.data = value
    after = {
        key: evaluate(group)
        for key, group in [
            ("train", eval_train),
            ("validation", encoded["validation"]),
            ("test", encoded["test"]),
        ]
    }
    random.seed(43)
    samples = []
    for _ in range(20):
        ids = [0]
        for _ in range(max_seq_len - 1):
            row = model(ids)[-1]
            maximum = max(v.data for v in row)
            weights = [math.exp(v.data - maximum) for v in row]
            token = random.choices(range(len(chars)), weights=weights)[0]
            if token == 0:
                break
            ids.append(token)
            del row
            gc.collect()
        samples.append("".join(chars[i] for i in ids[1:]))
        gc.collect()
    results = dict(
        seed=42,
        steps=len(history),
        batch_size=2,
        config=config,
        feedforward="relu",
        parameters=len(params),
        split_sizes={k: len(v) for k, v in splits.items()},
        train_eval_names=len(eval_train),
        before=before,
        after=after,
        losses=history,
        tokens=token_history,
        samples=samples,
        best_step=best_step,
        best_tokens=best_tokens,
        validation_history=validation_history,
        tokens_seen=tokens_seen,
        token_target=token_target,
        tokens_per_parameter=tokens_seen / len(params),
        corpus_tokens=corpus_tokens,
        unique_names_seen=len(seen_names),
        elapsed_seconds=time.monotonic() - started,
    )
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("After:", after, flush=True)
    print("Samples:", *samples, sep="\n  ", flush=True)
    print(f"Saved results and model to {output}", flush=True)
    gc.enable()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--d-model", type=int, default=8)
    parser.add_argument("--d-ff", type=int, help="Defaults to 4 * d_model")
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--run", default="names_run")
    parser.add_argument("--splits")
    parser.add_argument("--tokens-per-parameter", type=float, default=0)
    parser.add_argument("--tokens", type=int, help="Exact training token budget")
    parser.add_argument("--eval-every", type=int, help="Validation interval in steps")
    args = parser.parse_args()
    main(
        args.steps,
        args.d_model,
        args.d_ff,
        args.layers,
        args.run,
        args.splits,
        args.tokens_per_parameter,
        args.tokens,
        args.eval_every,
    )
