# EH NanoChat

A small language model built from scalar automatic differentiation up to causal
attention, trained on names and short Bible verses. The core fits in [llm.py](llm.py):
Python numbers, lists, and the chain rule.

## Why I built this

This project is inspired by Andrej Karpathy's work on building language models from scratch. I wanted to rebuild the core pieces from memory and understand how they fit together.

I started with name generation to keep the dataset and training loop simple, then experimented with short Bible verses to see what the same model could learn from longer sequences.

## Results

| Experiment     | Parameters | Test perplexity |
| -------------- | ---------- | --------------- |
| Names (SwiGLU) | 12,280     | 8.07            |
| Names (ReLU)   | 14,680     | 8.45            |
| Bible (ReLU)   | 16,040     | 8.45            |

Selected generated samples from the [recorded runs](docs/results.json):

- **Names (SwiGLU):** **natale**, `isaby`, `mainy`
- **Names (ReLU):** **Ethan**, **ayla**, **lea**, **cori**, `ardenia`
- **Bible (ReLU):**

  ```text
  and sond jethom, thand nore ave, hathsh mould,
  than dey angth wi; ar, and atw owoulh, out; akseph,
  ```

The models learn local patterns, but the Bible samples are still mostly
incoherent. Perplexity is measured on held-out character targets; the names and
Bible runs use different datasets and vocabularies, so their scores aren't a
direct comparison. See [TRAINING.md](TRAINING.md) for full training commands,
checkpoint formats, loss curves, and evaluation results.

## Training curve

The names ReLU model trained on **245,600 character tokens** with **14,680
parameters**. The blue line shows 50-step average training loss; orange points
show validation loss on held-out names.

![Names ReLU training and validation loss against optimizer steps and tokens processed](docs/figures/names-relu.png)

Our token-budget experiments are inspired by
[Hoffmann et al., _Training Compute-Optimal Large Language Models_ (2022)](https://arxiv.org/abs/2203.15556).
The approximately 20-tokens-per-parameter guideline is an exploratory heuristic
here, not a fitted scaling law for tiny character models.

## Autograd: build a graph, then walk it backward

Each operation records its parents and local derivatives. `backward()` visits the
graph in reverse topological order and adds each contribution to its parent's
gradient. A shared input receives a contribution from every use. This is reverse-mode
automatic differentiation; [Baydin et al.'s survey](https://arxiv.org/abs/1502.05767)
provides background on the method.

![Forward computation and backward gradient accumulation](docs/figures/autograd.png)

```python
from llm import Node

x = Node(3)
y = x * x + x
y.backward()
print(y.data, x.grad)  # 12, 7.0
```

Here `dy/dx = x + x + 1 = 7`. The two multiplication edges must both contribute,
even though they have the same parent.

The notebook also draws the full scalar graph of a small neuron computation,
including each operation's value and gradient:

![Scalar neuron computation graph exported from autograd.ipynb](docs/figures/notebook-autograd.svg)

## From a scalar to a layer

A `Node` holds one number. Vectors and matrices are ordinary Python lists of
nodes. Matrix multiplication builds its dot products from the same scalar
operations, so gradients flow all the way back to inputs and weights.

```mermaid
flowchart LR
    N["Node<br/>data: one scalar<br/>grad: accumulated derivative<br/>edges: parents + local derivatives"]
    V["Vector<br/>[Node, Node, ...]<br/>one token's features: d_in"]
    M["Sequence matrix X<br/>one vector per token<br/>shape: T × d_in"]
    L["Linear layer<br/>Y = X Wᵀ<br/>W: d_out × d_in"]
    Y["Output matrix Y<br/>T × d_out<br/>every output is a Node"]
    N --> V --> M --> L --> Y
```

```python
from llm import Linear, Node

x = [[Node(1), Node(2), Node(3)]]  # one token, three features
layer = Linear(3, 2)
y = layer(x)                     # one row, two output Nodes
sum(y[0]).backward()
```

`Module` supplies `layer(x)` and recursively gathers trainable nodes through
`model.parameters()`. Linear layers are bias-free in this implementation.

## The language model

Character IDs select learned token embeddings. Learned positional embeddings are
added elementwise, then the sequence passes through pre-norm transformer blocks.
The model returns logits for the next character at every position. The pre-norm
layout and final normalization follow the decoder design described in
[GPT-2, §2.3](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf#page=4).
[GPT-3, §2.1](https://arxiv.org/html/2005.14165v4#S2.SS1) builds on that design.
This project uses RMSNorm and character IDs in its own smaller implementation.

```mermaid
flowchart TD
    ID["Character IDs<br/>length T"] --> E["Token embedding lookup<br/>T × d_model"]
    P["Learned positional embeddings"] --> SUM["Elementwise add"]
    E --> SUM
    SUM --> X
    subgraph BLOCK["Transformer block — repeated num_layers times"]
        X["Input X"] --> N1["RMSNorm"]
        N1 --> A["Single-head causal self-attention"]
        A --> R1["Elementwise residual add"]
        X --> R1
        R1 --> N2["RMSNorm"]
        N2 --> FF["Feedforward<br/>ReLU or SwiGLU"]
        FF --> R2["Elementwise residual add"]
        R1 --> R2
    end
    R2 --> FN["Final RMSNorm"]
    FN --> PROJ["Linear vocabulary projection"]
    PROJ --> LOGITS["Next-character logits<br/>T × vocab_size"]
    LOGITS --> LOSS["Training: cross-entropy<br/>against characters shifted by one"]
    LOGITS --> SAMPLE["Generation: softmax + sample<br/>append character and repeat"]
```

Attention projects `X` into `Q`, `K`, and `V`. Position `i` uses only positions
`0…i`, including itself:

$$
\operatorname{Attention}(X)_i =
\operatorname{softmax}\!\left(\frac{q_i K_{\leq i}^{\mathsf T}}{\sqrt{d_{model}}}\right)V_{\leq i}.
$$

The implementation enforces causality by slicing the keys and values. There is
one attention head. Scaled dot-product attention and decoder masking are described
in [Attention Is All You Need, §§3.2.1–3.2.3](https://arxiv.org/abs/1706.03762).
The residual additions use the skip-connection pattern of
[He et al.](https://arxiv.org/abs/1512.03385), incorporated into Transformer blocks
by Vaswani et al.

RMSNorm normalizes each token's features independently, following
[Zhang and Sennrich (2019)](https://arxiv.org/abs/1910.07467). GPT-2 uses LayerNorm;
RMSNorm is a separate choice in this project.

## Two feedforward variants

### ReLU

The current training default uses two projections and a hidden width of
`d_ff = 4 * d_model` unless explicitly overridden. The two-projection ReLU
feedforward block and 4× hidden width are described in
[Attention Is All You Need, §3.3](https://arxiv.org/abs/1706.03762).

```mermaid
flowchart LR
    X["X<br/>T × d_model"] --> W1["W1<br/>d_model → d_ff"]
    W1 --> R["ReLU<br/>max(0, x)"]
    R --> W2["W2<br/>d_ff → d_model"]
    W2 --> Y["Output<br/>T × d_model"]
```

$$\operatorname{FFN}(x) = W_2(\operatorname{ReLU}(W_1(x))).$$

### SwiGLU

The earlier names experiment used three projections. `W1` builds a gate, `W3`
builds an independent feature vector, and their elementwise product feeds `W2`.
`SiLU(z) = z * sigmoid(z)`. SwiGLU is introduced in
[Shazeer, _GLU Variants Improve Transformer_, §2 (2020)](https://arxiv.org/abs/2002.05202).

```mermaid
flowchart LR
    X["X"] --> W1["W1<br/>d_model → d_ff"]
    X --> W3["W3<br/>d_model → d_ff"]
    W1 --> S["SiLU"]
    S --> MUL["Elementwise multiply"]
    W3 --> MUL
    MUL --> W2["W2<br/>d_ff → d_model"]
    W2 --> Y["Output"]
```

$$\operatorname{SwiGLU}(x) = W_2(\operatorname{SiLU}(W_1(x)) \odot W_3(x)).$$

Both classes remain in `llm.py`. The training CLI currently builds ReLU blocks;
`inference.py` also loads the older SwiGLU checkpoints. These choices make this a
small custom transformer, rather than an exact GPT-2 reproduction.

## AdamW: one parameter update

AdamW keeps a moving average of gradients (`m`) and squared gradients (`v`).
Bias correction adjusts the initial updates. Weight decay shrinks the parameter
separately from the gradient update. The adaptive moments and bias correction come
from [Kingma and Ba, _Adam_ (2015)](https://arxiv.org/abs/1412.6980); decoupled
weight decay comes from [Loshchilov and Hutter, _Decoupled Weight Decay
Regularization_ (2019)](https://arxiv.org/abs/1711.05101).

The update below follows the implementation, with `t` starting at 1:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)g_t,\\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)g_t^2,\\
\alpha_t &= \eta\frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t},\\
w_t &= (1-\eta\lambda)w_{t-1}
       - \alpha_t\frac{m_t}{\sqrt{v_t}+\epsilon}.
\end{aligned}
$$

```python
from llm import AdamW, Node

weight = Node(1.0)
optimizer = AdamW([weight], lr=0.001, weight_decay=0.01)
weight.grad = 0.1
optimizer.step()
print(round(weight.data, 6))  # 0.99899
optimizer.zero_grad()
```

Using the default betas `(0.9, 0.999)`, the first step gives `m = 0.01` and
`v = 0.00001`. Weight decay changes `1.0` to `0.99999`; the adaptive gradient
update subtracts approximately `0.001`.

During training, each step clears gradients, accumulates the batch's loss
gradients, clips their global norm, and updates the parameters with AdamW.
For gradient-norm clipping, see [Pascanu et al., §3.2 (2013)](https://arxiv.org/abs/1211.5063);
[GPT-3, Appendix B](https://arxiv.org/html/2005.14165v4#A2) also documents global-norm
clipping in language-model training.

## Linear warmup and cosine learning-rate decay

Warmup raises the learning rate linearly from zero to `max_lr`. Cosine decay then
lowers it to `min_lr` over the rest of the token or step budget. Cosine annealing
is described in [Loshchilov and Hutter, _SGDR_ (2017)](https://arxiv.org/abs/1608.03983).
Here we use one cosine decay without restarts. The combination of **linear warmup
and cosine decay** is also documented in [GPT-3, Appendix B](https://arxiv.org/html/2005.14165v4#A2);
the numerical example below uses this project's smaller training budget.

![Linear warmup followed by cosine learning-rate decay](docs/figures/learning-rate.png)

```python
from llm import learning_rate_schedule

lr = learning_rate_schedule(
    step=550,
    max_lr=0.001,
    min_lr=0.0001,
    warmup_steps=100,
    total_steps=1000,
)
print(round(lr, 6))  # 0.00055
optimizer.lr = lr
```

| Step         | Learning rate | Phase           |
| ------------ | ------------- | --------------- |
| 0            | 0             | Warmup starts   |
| 50           | 0.0005        | Linear warmup   |
| 100          | 0.001         | Peak            |
| 550          | 0.00055       | Cosine midpoint |
| 1,000 onward | 0.0001        | Minimum         |

For token-budget runs, the trainer supplies processed character-token counts to
the same schedule, so warmup and decay track actual data consumed.

## Run it

Use Python 3.10 or newer. Commands run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s . -p 'test_*.py'
python prepare_names.py
python train_names.py --splits names_expanded.json \
  --d-model 4 --layers 1 --tokens 256 --eval-every 10 --run names_run_smoke
python inference.py names_run_smoke/model.json --prompt mar --samples 3
```

This short run exercises the pipeline. The documented experiments trained for
hundreds of thousands of character targets; scalar Python training takes hours.
Checkpoints are generated locally and excluded from Git.

Regenerate the README figures with `python docs/draw_figures.py`.

## References

| Component / context                      | Primary paper or background reference                                                                                                                                                       |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reverse-mode autodiff background         | Baydin et al. (2018), [_Automatic Differentiation in Machine Learning: a Survey_](https://arxiv.org/abs/1502.05767)                                                                         |
| Attention, causal masking, ReLU FFN      | Vaswani et al. (2017), [_Attention Is All You Need_](https://arxiv.org/abs/1706.03762), §§3.2–3.3                                                                                           |
| Residual connections                     | He et al. (2016), [_Deep Residual Learning for Image Recognition_](https://arxiv.org/abs/1512.03385)                                                                                        |
| GPT-2 decoder and pre-norm layout        | Radford et al. (2019), [_Language Models are Unsupervised Multitask Learners_](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), §2.3 |
| GPT-3 architecture and training schedule | Brown et al. (2020), [_Language Models are Few-Shot Learners_](https://arxiv.org/abs/2005.14165), §2.1 and Appendix B                                                                       |
| RMSNorm                                  | Zhang and Sennrich (2019), [_Root Mean Square Layer Normalization_](https://arxiv.org/abs/1910.07467)                                                                                       |
| SwiGLU                                   | Shazeer (2020), [_GLU Variants Improve Transformer_](https://arxiv.org/abs/2002.05202), §2                                                                                                  |
| Adam moments and bias correction         | Kingma and Ba (2015), [_Adam: A Method for Stochastic Optimization_](https://arxiv.org/abs/1412.6980)                                                                                       |
| AdamW / decoupled weight decay           | Loshchilov and Hutter (2019), [_Decoupled Weight Decay Regularization_](https://arxiv.org/abs/1711.05101)                                                                                   |
| Cosine annealing                         | Loshchilov and Hutter (2017), [_SGDR: Stochastic Gradient Descent with Warm Restarts_](https://arxiv.org/abs/1608.03983)                                                                    |
| Gradient-norm clipping                   | Pascanu et al. (2013), [_On the Difficulty of Training Recurrent Neural Networks_](https://arxiv.org/abs/1211.5063), §3.2                                                                   |
| Model/data scaling                       | Hoffmann et al. (2022), [_Training Compute-Optimal Large Language Models_](https://arxiv.org/abs/2203.15556)                                                                                |

[MIT license](LICENSE).
