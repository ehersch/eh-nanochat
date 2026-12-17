"""Build a small character-level dataset of short King James Bible verses.

Downloads the public-domain KJV from Project Gutenberg, keeps verses of at most
--max-chars characters, lowercases them, and writes train/validation/test splits.
Newline marks the start and end of every verse.
"""
import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

URL = 'https://www.gutenberg.org/cache/epub/10/pg10.txt'
HERE = Path(__file__).parent
ALLOWED = set(" abcdefghijklmnopqrstuvwxyz,.:;?'!")


def load_verses(text):
    text = text[text.index('1:1 In the beginning'):text.index('*** END')]
    verses = re.split(r'(?:^|\s)\d+:\d+ ', ' ' + text)
    verses = [' '.join(v.split()).replace('’', "'") for v in verses if v.strip()]
    # The last verse of each book runs into the next book's title.
    return [re.sub(r'\s*The (First|Second|Third)? ?(Book|Epistle|Gospel|General|Lamentations|Song|Acts|Revelation).*$',
                   '', v) for v in verses]


def main(max_chars, output):
    source = HERE / 'bible_kjv.txt'
    if not source.exists():
        print(f'Downloading {URL}...', flush=True)
        urllib.request.urlretrieve(URL, source)
    verses = load_verses(source.read_text(encoding='utf-8'))
    short = sorted({v.lower() for v in verses if len(v) <= max_chars and set(v.lower()) <= ALLOWED})
    random.seed(42)
    random.shuffle(short)
    n = len(short)
    splits = {'train': short[:int(.8*n)], 'validation': short[int(.8*n):int(.9*n)], 'test': short[int(.9*n):]}
    chars = ['\n'] + sorted(ALLOWED)
    Path(output).write_text(json.dumps(dict(source=URL, max_chars=max_chars, chars=chars, **splits), indent=2) + '\n')
    targets = sum(len(v) + 1 for v in splits['train'])
    print(f'{n} verses (of {len(verses)}) up to {max_chars} chars; vocab {len(chars)}; '
          f'{targets:,} training character targets -> {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-chars', type=int, default=64)
    parser.add_argument('--output', default=str(HERE / 'bible_verses.json'))
    args = parser.parse_args()
    main(args.max_chars, args.output)
