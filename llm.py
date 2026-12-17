import math
import random


class Node:
    def __init__(self, data, edges=(), label=None, _op=None):
        self.data = data
        self.grad = 0.0
        self.edges = edges  # (parent, local derivative)
        self.label = label
        self._op = _op

    def __repr__(self):
        return f"Node(data={self.data})"

    @property
    def children(self):
        return {parent for parent, _ in self.edges}

    def __add__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        return Node(self.data + other.data, ((self, 1), (other, 1)), _op="+")

    def __mul__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        return Node(
            self.data * other.data, ((self, other.data), (other, self.data)), _op="*"
        )

    __radd__ = __add__
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __pow__(self, power):
        derivative = power * self.data ** (power - 1) if power else 0
        return Node(self.data**power, ((self, derivative),), _op="pow")

    def __truediv__(self, other):
        return self * (other**-1)

    def __rtruediv__(self, other):
        return other * (self**-1)

    def exp(self):
        value = math.exp(self.data)
        return Node(value, ((self, value),), _op="exp")

    def log(self):
        return Node(math.log(self.data), ((self, 1 / self.data),), _op="log")

    def relu(self):
        return Node(max(0, self.data), ((self, float(self.data > 0)),), _op="relu")

    def sigmoid(self):
        e = math.exp(-abs(self.data))
        value = 1 / (1 + e) if self.data >= 0 else e / (1 + e)
        return Node(value, ((self, value * (1 - value)),), _op="sigmoid")

    def backward(self):
        # Reset intermediate gradients; leaf gradients accumulate across calls.
        topo, visited = [], set()

        def visit(node):
            if node not in visited:
                visited.add(node)
                for parent, _ in node.edges:
                    visit(parent)
                topo.append(node)

        visit(self)
        for node in topo:
            if node.edges:
                node.grad = 0.0
        self.grad += 1.0
        for node in reversed(topo):
            for parent, derivative in node.edges:
                parent.grad += node.grad * derivative


# Vectors are lists of Nodes; matrices are lists of rows.
def _dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Node(0))


def add(A, B):
    return [[a + b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def matmul_T(A, B):
    """Multiply A [m, k] by B^T [k, n], returning [m, n]."""
    return [[_dot(row_a, row_b) for row_b in B] for row_a in A]


def matmul(A, B):
    """Multiply A [m, k] by B [k, n], returning [m, n]."""
    columns = list(zip(*B))
    return [[_dot(row, column) for column in columns] for row in A]


class Module:
    def __call__(self, x):
        return self.forward(x)

    def parameters(self):
        def collect(value):
            if isinstance(value, Node):
                return [value]
            if isinstance(value, Module):
                return value.parameters()
            if isinstance(value, list):
                return [p for item in value for p in collect(item)]
            return []

        return list(
            dict.fromkeys(p for value in vars(self).values() for p in collect(value))
        )


class Linear(Module):
    def __init__(self, d_in, d_out):
        self.weights = [
            [Node(random.gauss(0, d_in**-0.5)) for _ in range(d_in)]
            for _ in range(d_out)
        ]

    def forward(self, x):
        return matmul_T(x, self.weights)


def softmax(x):
    result = []
    for row in x:
        maximum = max(value.data for value in row)
        numerator = [(value - maximum).exp() for value in row]
        denominator = sum(numerator)
        result.append([value / denominator for value in numerator])
    return result


class Attention(Module):
    def __init__(self, d_model):
        self.d_model = d_model
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)

    def forward(self, x):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scale = self.d_model**-0.5

        result = []
        for i, query in enumerate(q):
            scores = [_dot(query, key) * scale for key in k[: i + 1]]
            weights = softmax([scores])
            result.append(matmul(weights, v[: i + 1])[0])
        return result


class RMSNorm(Module):
    def __init__(self, dim, eps=0.001):
        self.dim = dim
        self.eps = eps
        self.weights = [Node(1) for _ in range(dim)]

    def forward(self, x):
        result = []
        for row in x:
            rms = (sum(v * v for v in row) / self.dim + self.eps) ** 0.5
            result.append([v / rms * w for v, w in zip(row, self.weights)])
        return result


class SwiGLU(Module):
    def __init__(self, d_model, d_ff):
        self.W1 = Linear(d_model, d_ff)
        self.W2 = Linear(d_ff, d_model)
        self.W3 = Linear(d_model, d_ff)

    def forward(self, x):
        gate, up = self.W1(x), self.W3(x)
        hidden = [
            [g * g.sigmoid() * u for g, u in zip(grow, urow)]
            for grow, urow in zip(gate, up)
        ]
        return self.W2(hidden)


class FeedForward(Module):
    def __init__(self, d_model, d_ff=None):
        d_ff = 4 * d_model if d_ff is None else d_ff
        self.W1 = Linear(d_model, d_ff)
        self.W2 = Linear(d_ff, d_model)

    def forward(self, x):
        hidden = [[value.relu() for value in row] for row in self.W1(x)]
        return self.W2(hidden)


class AttentionBlock(Module):
    # pre-norm
    def __init__(self, d_model, d_ff):
        self.attn_norm = RMSNorm(d_model)
        self.attn = Attention(d_model)
        self.ff_norm = RMSNorm(d_model)
        self.ff = FeedForward(d_model, d_ff)

    def forward(self, x):
        x = add(x, self.attn(self.attn_norm(x)))
        return add(x, self.ff(self.ff_norm(x)))


class TransformerLM(Module):
    def __init__(self, d_model, d_ff, num_layers, vocab_size, max_seq_len=1024):
        self.embedding = [
            [Node(random.gauss(0, 0.02)) for _ in range(d_model)]
            for _ in range(vocab_size)
        ]
        self.pos_embed = [
            [Node(random.gauss(0, 0.02)) for _ in range(d_model)]
            for _ in range(max_seq_len)
        ]
        self.layers = [AttentionBlock(d_model, d_ff) for _ in range(num_layers)]
        self.final_norm = RMSNorm(d_model)
        self.final_proj = Linear(d_model, vocab_size)

    def forward(self, token_ids):
        x = [self.embedding[token] for token in token_ids]
        x = [
            [value + pos for value, pos in zip(row, self.pos_embed[i])]
            for i, row in enumerate(x)
        ]
        for layer in self.layers:
            x = layer(x)

        return self.final_proj(self.final_norm(x))


# ------------- Training code -------------
def cross_entropy(logits, targets):
    losses = []
    for row, target in zip(logits, targets):
        maximum = max(v.data for v in row)
        shifted = [v - maximum for v in row]
        losses.append(sum(v.exp() for v in shifted).log() - shifted[target])
    return sum(losses) / len(losses)


def gradient_clipping(parameters, max_l2_norm=1.0):
    parameters = list(parameters)
    norm = math.sqrt(sum(p.grad**2 for p in parameters))
    scale = min(1, max_l2_norm / (norm + 1e-6))
    for p in parameters:
        p.grad *= scale


def learning_rate_schedule(step, max_lr, min_lr, warmup_steps, total_steps):
    if step < warmup_steps:
        return (step / warmup_steps) * max_lr
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (max_lr - min_lr)


class AdamW:
    def __init__(
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ):
        self.params = list(params)
        self.lr, self.betas = lr, betas
        self.eps, self.weight_decay = eps, weight_decay
        self.m = [0.0] * len(self.params)
        self.v = [0.0] * len(self.params)
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = 0.0

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        alpha = self.lr * math.sqrt(1 - b2**self.t) / (1 - b1**self.t)
        for i, p in enumerate(self.params):
            self.m[i] = b1 * self.m[i] + (1 - b1) * p.grad
            self.v[i] = b2 * self.v[i] + (1 - b2) * p.grad**2
            p.data *= 1 - self.lr * self.weight_decay
            p.data -= alpha * self.m[i] / (math.sqrt(self.v[i]) + self.eps)


def train(
    model,
    tokens,
    steps=100,
    context_length=8,
    batch_size=1,
    lr=1e-3,
    min_lr=0,
    warmup_steps=0,
    max_grad_norm=1.0,
):
    """Train on a flat list of token IDs; return the loss at each step."""
    params = model.parameters()
    optimizer = AdamW(params, lr=lr)
    losses = []
    for step in range(steps):
        optimizer.lr = learning_rate_schedule(step, lr, min_lr, warmup_steps, steps)
        optimizer.zero_grad()
        total_loss = 0.0
        for _ in range(batch_size):
            start = random.randrange(len(tokens) - context_length)
            x = tokens[start : start + context_length]
            y = tokens[start + 1 : start + context_length + 1]
            loss = cross_entropy(model(x), y) / batch_size
            loss.backward()
            total_loss += loss.data
        gradient_clipping(params, max_grad_norm)
        optimizer.step()
        losses.append(total_loss)
    return losses
