"""Expand US first names while preserving the original held-out names."""
import json
import random
from pathlib import Path

from names_dataset import NameDataset


if __name__ == '__main__':
    root = Path(__file__).parent
    original = json.loads((root / 'names_run/splits.json').read_text())
    held_out = set(original['validation'] + original['test'])
    print('Loading US first names...', flush=True)
    nd = NameDataset(load_last_names=False)
    names = sorted({name.lower() for name, info in nd.first_names.items()
                    if 'US' in info['rank'] and name.isascii() and name.isalpha()
                    and 2 <= len(name) <= 12} - held_out)
    random.Random(42).shuffle(names)
    splits = dict(train=names, validation=original['validation'], test=original['test'])
    path = root / 'names_expanded.json'
    path.write_text(json.dumps(splits, indent=2) + '\n')
    print(f'{len(names):,} training names; {sum(len(n)+1 for n in names):,} character targets', flush=True)
    print(f'Saved {path}', flush=True)
