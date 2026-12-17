import math
import random
import unittest

from llm import (
    Node,
    Linear,
    RMSNorm,
    FeedForward,
    TransformerLM,
    matmul,
    matmul_T,
    AdamW,
    cross_entropy,
    gradient_clipping,
    learning_rate_schedule,
    train,
)


class NodeTests(unittest.TestCase):
    def test_arithmetic_gradients(self):
        cases = [
            (lambda x: -x, -1),
            (lambda x: x - 2, 1),
            (lambda x: 2 - x, -1),
            (lambda x: sum([x, x]), 2),
            (lambda x: x / 2, 0.5),
            (lambda x: 2 / x, -2 / 9),
            (lambda x: x**3, 27),
            (lambda x: x.exp(), math.exp(3)),
            (lambda x: x * x + x, 7),
        ]
        for operation, expected in cases:
            with self.subTest(operation=operation):
                x = Node(3)
                operation(x).backward()
                self.assertAlmostEqual(x.grad, expected)
                self.assertEqual(x.data, 3)

    def test_relu(self):
        for value in [-2, 0, 3]:
            x = Node(value)
            y = x.relu()
            y.backward()
            self.assertEqual(y.data, max(0, value))
            self.assertEqual(x.grad, float(value > 0))

    def test_composite_gradient_matches_finite_difference(self):
        def f(x, y):
            return ((x * y + x**2) / (y + 3)).sigmoid()

        x, y = Node(0.7), Node(-0.4)
        f(x, y).backward()
        eps = 1e-6
        for index, node in enumerate([x, y]):
            plus, minus = [x.data, y.data], [x.data, y.data]
            plus[index] += eps
            minus[index] -= eps
            numerical = (f(*map(Node, plus)).data - f(*map(Node, minus)).data) / (
                2 * eps
            )
            self.assertAlmostEqual(node.grad, numerical, places=7)

    def test_repeated_backward_accumulates_leaf_gradients(self):
        x = Node(3)
        y = (x * x) ** 2
        y.backward()
        self.assertEqual(x.grad, 108)
        y.backward()
        self.assertEqual(x.grad, 216)
        x.grad = 0
        y.backward()
        self.assertEqual(x.grad, 108)

    def test_sigmoid_extremes(self):
        for value, expected in [(-1000, 0), (0, 0.5), (1000, 1)]:
            x = Node(value)
            y = x.sigmoid()
            y.backward()
            self.assertEqual(y.data, expected)
            self.assertAlmostEqual(x.grad, expected * (1 - expected))

    def test_zero_power_at_zero(self):
        x = Node(0)
        y = x**0
        y.backward()
        self.assertEqual(y.data, 1)
        self.assertEqual(x.grad, 0)

    def test_leaf_backward_and_independent_children(self):
        x, y = Node(2), Node(3)
        self.assertIsNot(x.children, y.children)
        x.backward()
        x.backward()
        self.assertEqual(x.grad, 2)


class MatrixTests(unittest.TestCase):
    def values(self, matrix):
        return [[x.data for x in row] for row in matrix]

    def test_rectangular_products(self):
        a = [[1, 2, 3], [4, 5, 6]]
        b = [[7, 8], [9, 10], [11, 12]]
        expected = [[58, 64], [139, 154]]
        self.assertEqual(self.values(matmul(a, b)), expected)
        self.assertEqual(self.values(matmul_T(a, [[7, 9, 11], [8, 10, 12]])), expected)

    def test_product_gradients(self):
        for multiply in (matmul, matmul_T):
            x, w = Node(2), Node(3)
            multiply([[x, x]], [[w, w]] if multiply is matmul_T else [[w], [w]])[0][
                0
            ].backward()
            self.assertEqual(x.grad, 6)
            self.assertEqual(w.grad, 4)

    def test_linear_vector_matrix_and_gradients(self):
        layer = Linear(2, 3)
        layer.weights = [[Node(1), Node(2)], [Node(3), Node(4)], [Node(5), Node(6)]]
        x = [Node(2), Node(3)]
        output = layer([x])[0]
        self.assertEqual([v.data for v in output], [8, 18, 28])
        self.assertEqual(
            self.values(layer([[2, 3], [4, 5]])), [[8, 18, 28], [14, 32, 50]]
        )
        sum(output).backward()
        self.assertEqual([v.grad for v in x], [9, 12])
        self.assertEqual([[v.grad for v in row] for row in layer.weights], [[2, 3]] * 3)
        self.assertEqual(len(layer.parameters()), 6)
        self.assertTrue(all(not p.children for p in layer.parameters()))

    def test_linear_single_output(self):
        layer = Linear(2, 1)
        self.assertEqual(len(layer.parameters()), 2)
        self.assertEqual(len(layer([[1, 2]])[0]), 1)


class TransformerTests(unittest.TestCase):
    def test_feedforward_ratio(self):
        layer = FeedForward(3)
        self.assertEqual(len(layer.W1.weights), 12)
        self.assertEqual(len(layer.W2.weights), 3)
        self.assertEqual(len(layer.W2.weights[0]), 12)

    def test_rmsnorm_values_and_gradient(self):
        norm = RMSNorm(2)
        x = Node(3)
        y = norm([[x, Node(4)]])[0][0]
        self.assertAlmostEqual(y.data, 3 / math.sqrt(12.5 + norm.eps))
        y.backward()
        eps = 1e-6

        def f(value):
            return norm([[Node(value), Node(4)]])[0][0].data

        self.assertAlmostEqual(x.grad, (f(3 + eps) - f(3 - eps)) / (2 * eps))

    def test_model_forward_backward_and_parameters(self):
        random.seed(0)
        model = TransformerLM(2, 4, 1, 5, max_seq_len=4)
        output = model([0, 1, 2])
        self.assertEqual([len(row) for row in output], [5, 5, 5])
        params = model.parameters()
        self.assertEqual(len(params), 62)
        self.assertEqual(len(params), len(set(params)))
        self.assertTrue(all(not p.children for p in params))
        loss = sum(v * v for row in output for v in row)
        loss.backward()
        self.assertTrue(all(math.isfinite(p.grad) for p in params))
        groups = [model.embedding[0], model.pos_embed[0], model.final_norm.weights]
        block = model.layers[0]
        groups += [block.attn_norm.weights, block.ff_norm.weights]
        groups += [
            layer.parameters()
            for layer in [
                block.attn.q_proj,
                block.attn.k_proj,
                block.attn.v_proj,
                block.ff.W1,
                block.ff.W2,
                model.final_proj,
            ]
        ]
        for group in groups:
            self.assertTrue(any(abs(p.grad) > 1e-12 for p in group))
        parameter = block.ff.W1.weights[0][0]
        original = parameter.data
        eps = 1e-6

        def evaluate(value):
            parameter.data = value
            return sum(v.data**2 for row in model([0, 1, 2]) for v in row)

        numerical = (evaluate(original + eps) - evaluate(original - eps)) / (2 * eps)
        parameter.data = original
        self.assertAlmostEqual(parameter.grad, numerical, places=6)

    def test_model_causality(self):
        random.seed(1)
        model = TransformerLM(2, 4, 2, 5, max_seq_len=4)
        a, b = model([0, 1, 2]), model([0, 1, 4])
        self.assertEqual(
            [[v.data for v in row] for row in a[:2]],
            [[v.data for v in row] for row in b[:2]],
        )
        sum(a[0]).backward()
        self.assertTrue(
            all(p.grad == 0 for p in model.embedding[1] + model.embedding[2])
        )


class TrainingTests(unittest.TestCase):
    def test_stable_loss_and_gradients(self):
        x, y = Node(1000), Node(1001)
        loss = cross_entropy([[x, y]], [0])
        self.assertAlmostEqual(loss.data, math.log1p(math.e))
        loss.backward()
        self.assertAlmostEqual(x.grad, 1 / (1 + math.e) - 1)
        self.assertAlmostEqual(y.grad, math.e / (1 + math.e))

    def test_clipping_adam_and_schedule(self):
        x, y = Node(1), Node(2)
        x.grad, y.grad = 3, 4
        gradient_clipping([x, y])
        self.assertAlmostEqual(x.grad, 0.6, places=6)
        self.assertAlmostEqual(y.grad, 0.8, places=6)
        optimizer = AdamW([x], lr=0.1, betas=(0, 0), eps=0, weight_decay=0.1)
        optimizer.step()
        self.assertAlmostEqual(x.data, 0.89)
        optimizer.zero_grad()
        self.assertEqual(x.grad, 0)
        self.assertEqual(learning_rate_schedule(0, 1, 0.1, 2, 10), 0)
        self.assertEqual(learning_rate_schedule(2, 1, 0.1, 2, 10), 1)
        self.assertEqual(learning_rate_schedule(10, 1, 0.1, 2, 10), 0.1)

    def test_tiny_model_learns(self):
        random.seed(2)
        model = TransformerLM(2, 4, 1, 2, max_seq_len=2)
        losses = train(
            model, [0, 1] * 8, steps=30, context_length=2, batch_size=2, lr=0.03
        )
        self.assertTrue(all(math.isfinite(loss) for loss in losses))
        self.assertLess(sum(losses[-5:]), sum(losses[:5]))


if __name__ == "__main__":
    unittest.main()
