"""Export saved losses to CSV and plot them; --watch refreshes during training."""
import argparse
import ast
import csv
import json
import os
import random
import re
import time
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/eh-nanochat-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/eh-nanochat-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def token_counts(run):
    # Replay just the seeded sampler: the active run predates per-step token logging.
    plan = json.loads((run / 'plan.json').read_text())
    names = json.loads((run / 'splits.json').read_text())['train']
    random.seed(42)
    # Replay initialization's random draws without depending on the current architecture.
    norm_weights = (2 * plan['num_layers'] + 1) * plan['d_model']
    for _ in range(plan['parameters'] - norm_weights):
        random.gauss(0, 1)
    random.shuffle(names)
    counts = [0]
    index = total = 0
    while total < plan['target_tokens']:
        for _ in range(2):
            if index == len(names):
                random.shuffle(names)
                index = 0
            total += min(len(names[index]) + 1, plan['target_tokens'] - total)
            index += 1
            if total == plan['target_tokens']:
                break
        counts.append(total)
    return counts


def export(run, counts):
    log = (run / 'training.log').read_text()
    source = run / 'results.json' if (run / 'results.json').exists() else run / 'progress.json'
    data = json.loads(source.read_text()) if source.exists() else {}
    counts = data.get('tokens') or counts  # Newer runs log tokens seen per step.
    rows = []
    for i, loss in enumerate(data.get('losses', []), 1):
        rows.append(dict(series='train', step=i, tokens_seen=counts[i], loss=loss))
    if data.get('losses'):
        losses = data['losses']
        for i in range(50, len(losses) + 1, 50):
            rows.append(dict(series='train_mean_50', step=i, tokens_seen=counts[i],
                             loss=sum(losses[i-50:i])/50))
    for step, loss, tokens in re.findall(r'Step (\d+): loss ([\d.]+); tokens ([\d,]+)', log):
        if int(step) > len(data.get('losses', [])):
            rows.append(dict(series='train_mean_50', step=int(step),
                             tokens_seen=int(tokens.replace(',', '')), loss=float(loss)))
    baseline = re.search(r'^Before: (.+)$', log, re.M)
    if baseline:
        rows.append(dict(series='validation', step=0, tokens_seen=0,
                         loss=ast.literal_eval(baseline[1])['validation']['loss']))
    validation = data.get('validation_history', data.get('validation', []))
    for item in validation:
        rows.append(dict(series='validation', step=item['step'],
                         tokens_seen=item.get('tokens_seen', counts[item['step']]), loss=item['loss']))
    with (run / 'loss_curves.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['series', 'step', 'tokens_seen', 'loss'])
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, x, label in zip(axes, ['step', 'tokens_seen'], ['Optimizer step', 'Character tokens processed']):
        for series, title in [('train_mean_50', 'Training (50-step mean)'), ('validation', 'Validation')]:
            group = [r for r in rows if r['series'] == series]
            ax.plot([r[x] for r in group], [r['loss'] for r in group],
                    label=title, marker='o' if series == 'validation' else None, markersize=3)
        ax.set(xlabel=label, ylabel='Cross-entropy (nats / character)')
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle(f'{run.name}: training and validation loss')
    fig.savefig(run / 'loss_curves.png', dpi=180)
    fig.savefig(run / 'loss_curves.svg')
    plt.close(fig)
    print(f'Updated curves: {len(rows)} data points', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    # Older runs need the sampler replay; newer ones log per-step token counts.
    counts = token_counts(args.run) if (args.run / 'plan.json').exists() else None
    previous = None
    while True:
        files = [args.run / name for name in ['training.log', 'progress.json', 'results.json']]
        stamp = [p.stat().st_mtime_ns if p.exists() else 0 for p in files]
        if stamp != previous:
            try:
                export(args.run, counts)
                previous = stamp
            except json.JSONDecodeError:
                pass  # The trainer may be in the middle of writing a checkpoint.
        if not args.watch or (args.run / 'results.json').exists():
            break
        time.sleep(10)
