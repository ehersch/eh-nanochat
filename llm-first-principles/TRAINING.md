# Training and inference

This is a scalar, character-level language model built for learning. Runs below
have finished. The implementation lives in `llm.py`; `autograd.ipynb` imports it. The notebook's
graph visualization additionally needs the optional Python `graphviz` package and
a system Graphviz installation.

## Train weights from a fresh clone

All commands here run from the repository root. Use Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r llm-first-principles/requirements.txt
python -m unittest discover -s llm-first-principles -p 'test_*.py'
```

Prepare names directly from the installed `names-dataset` package. No previous
run directory is needed. The preparation script deterministically reconstructs
the original held-out names and excludes them from the larger training pool.

```bash
python llm-first-principles/prepare_names.py
```

For a quick end-to-end check, train a small model on 256 character targets:

```bash
python llm-first-principles/train_names.py \
  --splits llm-first-principles/names_expanded.json \
  --d-model 4 --layers 1 --tokens 256 --eval-every 10 --run names_run_smoke
python llm-first-principles/inference.py \
  llm-first-principles/names_run_smoke/model.json --prompt mar --samples 3
```

The smoke run verifies the workflow; useful samples need substantially more
training. To train the documented names ReLU configuration:

```bash
python llm-first-principles/train_names.py \
  --splits llm-first-principles/names_expanded.json \
  --d-model 20 --d-ff 80 --layers 3 --tokens 245600 --run names_run_relu
python llm-first-principles/inference.py \
  llm-first-principles/names_run_relu/model.json --prompt mar --samples 5
```

Checkpoints are generated locally and are excluded from Git; there are currently
no hosted pretrained weights. The inference paths above exist after training.
`model.json` saves the best validation weights; `final_model.json` saves the
weights at the end of training. Both contain configuration, vocabulary, and a flat
parameter list. Inference supports ReLU and historical SwiGLU checkpoints.
`--prompt` is a lowercase character prefix, and `--max-tokens` limits new tokens.

Scalar Python training at the documented sizes can take hours. Optional tmux use:

```bash
tmux new -s names-relu
# Run the training command above, piping through tee if you want training.log.
# Detach with Ctrl-b, then d. Ctrl-C interrupts the command.
```

## Completed names experiments

Both experiments used 18,081 US first names for training, 99 validation names,
and 100 test names. The training corpus contains 121,594 character targets. Each
run processed 245,600 targets with batch size 2, seed 42, AdamW, gradient clipping,
and a token-based warmup/cosine learning-rate schedule.

| Setting | SwiGLU | ReLU |
| --- | --- | --- |
| Original run directory | `names_run_chinchilla/` | `names_run_relu/` |
| Model width / layers | 20 / 3 | 20 / 3 |
| Feedforward width | 40 | 80 (4 × model width) |
| Feedforward | `W2(SiLU(W1(x)) * W3(x))` | `W2(ReLU(W1(x)))` |
| Parameters | 12,280 | 14,680 |
| Tokens per parameter | 20 | 16.73 |
| Best validation step | 18,000 | 18,000 |
| Best validation loss | 2.2057 | 2.2189 |
| Test loss | 2.0883 | 2.1338 |
| Test perplexity | 8.0713 | 8.4473 |
| Test next-character accuracy | 32.27% | 29.24% |

The completed `names_run_chinchilla` model uses **SwiGLU**. It was trained before
the default implementation changed to ReLU. Its older checkpoint lacks an
architecture label; inference treats unlabeled historical checkpoints as SwiGLU.
The current training CLI builds ReLU models and writes that label explicitly.

The ReLU experiment has about 20% more parameters with the requested 4× hidden
width. Initialization and sampling sequences also differ, and its Node engine
was updated. These are matched-data, matched-token experiments; the comparison
does not isolate activation functions or runtime performance.

The 20-tokens-per-parameter budget is an exploratory heuristic inspired by
[Chinchilla](https://arxiv.org/abs/2203.15556), not a calibrated optimum for these
tiny character models.

![SwiGLU names loss curves](../docs/figures/names-swiglu.png)

![ReLU names loss curves](../docs/figures/names-relu.png)

## Completed Bible experiment

`prepare_bible.py` downloads the King James Bible from
[Project Gutenberg #10](https://www.gutenberg.org/ebooks/10). It retains 2,130
verses of at most 64 characters using lowercase letters, spaces, and `,.:;?'!`.
The seed-42 split contains 1,704 training, 213 validation, and 213 test verses.
Newline marks each verse's start and end. The vocabulary has 35 characters and
the training corpus contains 91,434 character targets.

```bash
python llm-first-principles/prepare_bible.py
python llm-first-principles/train_names.py \
  --splits llm-first-principles/bible_verses.json \
  --d-model 20 --d-ff 80 --layers 3 --tokens-per-parameter 20 \
  --eval-every 500 --run bible_run_relu
python llm-first-principles/inference.py \
  llm-first-principles/bible_run_relu/model.json --prompt 'and the ' --samples 3
```

| Setting | Value |
| --- | --- |
| Architecture | ReLU, width 20, 3 layers, feedforward width 80 |
| Context length | 65 |
| Parameters | 16,040 |
| Training character targets | 320,800 |
| Optimizer steps | 2,988 |
| Best validation loss | 2.1215 |
| Test loss / perplexity | 2.1341 / 8.4497 |
| Test next-character accuracy | 37.78% |

Samples contain learned spelling and phrases, but remain mostly incoherent.

![Bible ReLU loss curves](../docs/figures/bible-relu.png)

## Export curves

`progress.json` stores losses at validation checkpoints, and `results.json`
stores final metrics, samples, and all per-step losses and token counts. New runs
log token counts directly. The plotter can also reconstruct them for older runs.
Capture terminal output as `training.log` when running the trainer:

```bash
mkdir -p llm-first-principles/names_run_plot
python llm-first-principles/train_names.py \
  --splits llm-first-principles/names_expanded.json \
  --d-model 4 --layers 1 --tokens 256 --run names_run_plot \
  2>&1 | tee llm-first-principles/names_run_plot/training.log
python llm-first-principles/plot_losses.py llm-first-principles/names_run_plot
```

The plotter writes `loss_curves.csv`, `loss_curves.png`, and `loss_curves.svg`.
The CSV includes raw per-step training loss; plots use 50-step training averages
and validation loss. `--watch` refreshes files during a run.

Recorded metrics and representative samples are versioned in
[docs/results.json](../docs/results.json); the figures above are also versioned.
Generated datasets, checkpoints, and full run directories stay local. The
[MIT license](../LICENSE) covers this project's code; external datasets retain
their own terms and provenance.
