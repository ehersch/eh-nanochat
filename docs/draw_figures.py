"""Regenerate the README's autograd and learning-rate figures."""
import os
import sys
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/eh-nanochat-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/eh-nanochat-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm import learning_rate_schedule

OUT = ROOT / 'docs' / 'figures'
OUT.mkdir(exist_ok=True)


def autograd():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    positions = {'x': (0, 0), 'square': (2, 1), 'y': (4, 0)}
    for ax, backward in zip(axes, [False, True]):
        labels = {'x': 'x = 3', 'square': 'x × x = 9', 'y': 'y = 12'}
        if backward:
            labels = {'x': 'x.grad = 7', 'square': 'grad = 1', 'y': 'y.grad = 1'}
        for name, pos in positions.items():
            ax.text(*pos, labels[name], ha='center', va='center', fontsize=12,
                    bbox=dict(boxstyle='round,pad=.7', fc='#eef4fb', ec='#355b83'), zorder=3)
        edges = [('x', 'square', .2), ('x', 'square', -.2), ('square', 'y', 0), ('x', 'y', 0)]
        for source, target, curve in edges:
            a, b = positions[source], positions[target]
            if backward:
                a, b = b, a
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=15,
                         shrinkA=42, shrinkB=42, connectionstyle=f'arc3,rad={curve}',
                         color='#c24e30' if backward else '#355b83', lw=1.8))
        ax.text(1, 1.3, '3 + 3 = 6' if backward else 'two uses of x', ha='center', fontsize=10)
        ax.text(3.1, .8, '× 1' if backward else '+', ha='center', fontsize=11)
        ax.text(2, -.25, '+ 1' if backward else 'direct use of x', ha='center', fontsize=10)
        ax.set(xlim=(-.8, 4.9), ylim=(-.7, 1.9))
        ax.set_title('Backward: add every gradient contribution' if backward else 'Forward: y = x × x + x', pad=12)
        ax.axis('off')
    for ext in ['png', 'svg']:
        fig.savefig(OUT / f'autograd.{ext}', dpi=180)
    plt.close(fig)


def schedule():
    steps = range(1001)
    rates = [learning_rate_schedule(t, 1e-3, 1e-4, 100, 1000) for t in steps]
    fig, ax = plt.subplots(figsize=(9, 3.8), layout='constrained')
    ax.axvspan(0, 100, color='#dcebf8', label='Linear warmup')
    ax.plot(steps, rates, lw=2.5, color='#355b83', label='Learning rate')
    ax.axvline(100, color='#888', lw=1, ls='--')
    ax.annotate('Peak: 0.001', (100, .001), xytext=(180, .00092),
                arrowprops=dict(arrowstyle='->', color='#555'))
    ax.text(480, .00065, 'Cosine decay', color='#355b83', fontsize=12)
    ax.set(xlabel='Optimizer step', ylabel='Learning rate', xlim=(0, 1000), ylim=(0, .0011),
           title='Linear warmup → cosine decay')
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.grid(alpha=.2)
    ax.legend(loc='upper right')
    for ext in ['png', 'svg']:
        fig.savefig(OUT / f'learning-rate.{ext}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    autograd()
    schedule()
