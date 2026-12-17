# Names training experiments

Both runs train character-level language models on the same 18,081 US first names
and use the original 99 validation names and 100 test names. Each run processes
245,600 character targets, with two names per optimizer step, seed 42, AdamW,
gradient clipping, and a token-based warmup/cosine learning-rate schedule.

| Setting | SwiGLU run | ReLU run |
| --- | --- | --- |
| tmux session | `names-chinchilla` | `names-relu` |
| Output directory | `names_run_chinchilla/` | `names_run_relu/` |
| Model width | 20 | 20 |
| Layers | 3 | 3 |
| Feedforward width | 40 | 80 (4 × model width) |
| Feedforward | `W2(SiLU(W1(x)) * W3(x))` | `W2(ReLU(W1(x)))` |
| Parameters | 12,280 | 14,680 |
| Training character targets | 245,600 | 245,600 |
| Targets per parameter | 20 | about 16.73 |

The currently running `names-chinchilla` process uses **SwiGLU**. It loaded that
implementation before the source file changed to ReLU. Editing the file does not
change the code already loaded in the process. Keep this architecture label with
its checkpoints and results.

The ReLU experiment has about 20% more parameters with the requested 4× hidden
width. The runs share a data split and token budget; their compute costs and
initialization/sampling sequences can differ. The ReLU run also uses the newer
edge-based Node implementation. Wall-clock speed is therefore not an isolated
comparison of activation functions.

The 20-targets-per-parameter budget is an exploratory Chinchilla-inspired
heuristic. It has not been calibrated for these tiny character models.

## Attach and monitor

```bash
tmux attach -t names-chinchilla
tmux attach -t names-relu
```

Detach with Ctrl-b, then d. Ctrl-C interrupts training. Each session has a `curves`
window that updates `loss_curves.csv`, `loss_curves.png`, and `loss_curves.svg`.
Raw per-step losses are saved in `progress.json` at validation checkpoints and in
`results.json` on completion. `model.json` contains the best validation weights;
`final_model.json` contains the weights at the end of the token budget.

Generated run directories and datasets are excluded from Git. The ReLU run keeps
its launch command, plan, and a copy of the source used under its output directory.

## Bible verses run

A second character-level dataset of short King James Bible verses (public domain,
Project Gutenberg #10). `prepare_bible.py` keeps verses of at most 64 characters
that use only lowercase letters, space, and `,.:;?'!`. That leaves 2,130 of 30,682
verses, split 80/10/10 with seed 42 (1,704 / 213 / 213). Newline marks the start
and end of each verse. The vocabulary has 35 characters. The training split has
91,434 character targets, close to the size of the names corpus.

```bash
python prepare_bible.py            # writes bible_kjv.txt and bible_verses.json
python train_names.py --splits bible_verses.json --d-model 20 --d-ff 80 --layers 3 \
    --tokens-per-parameter 20 --eval-every 500 --run bible_run_relu
```

| Setting | Value |
| --- | --- |
| tmux session | `bible-relu` |
| Output directory | `bible_run_relu/` |
| Architecture | Same as the names ReLU run: width 20, 3 layers, `d_ff` 80 |
| Context length | 65 (longest verse + boundary) |
| Parameters | 16,040 (the larger vocabulary and context add positions and embeddings) |
| Training character targets | 320,800 (20 per parameter, about 3.5 epochs) |
| Validation | every 500 steps |

`train_names.py` reads the vocabulary from the splits file's `chars` entry and sets
the context length from the longest example. It also logs tokens seen per step, so
`plot_losses.py` no longer replays the sampler for new runs. Verses are about six
times longer than names, so validation and sampling take several minutes each.
Expect the run to take roughly 6–7 hours on this machine alongside the names runs.
