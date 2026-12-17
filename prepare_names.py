"""Prepare US first names without requiring any previous training runs."""

import argparse
import json
import random
from pathlib import Path

from names_dataset import NameDataset


def build_splits(nd):
    # Recreate the original held-out set from the same top-500-per-gender pool.
    top = nd.get_top_names(n=500, country_alpha2="US")["US"]
    original = sorted({name.lower() for group in top.values() for name in group
                       if name.isascii() and name.isalpha() and 2 <= len(name) <= 12})
    random.Random(42).shuffle(original)
    n = len(original)
    validation = original[int(.8 * n):int(.9 * n)]
    test = original[int(.9 * n):]
    held_out = set(validation + test)
    names = sorted({name.lower() for name, info in nd.first_names.items()
                    if "US" in info["rank"] and name.isascii() and name.isalpha()
                    and 2 <= len(name) <= 12} - held_out)
    random.Random(42).shuffle(names)
    return dict(train=names, validation=validation, test=test)


def main(output):
    print("Loading US first names...", flush=True)
    splits = build_splits(NameDataset(load_last_names=False))
    output.write_text(json.dumps(splits, indent=2) + "\n")
    names = splits["train"]
    print(f"{len(names):,} training names; {sum(len(n)+1 for n in names):,} character targets")
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "names_expanded.json")
    main(parser.parse_args().output)
