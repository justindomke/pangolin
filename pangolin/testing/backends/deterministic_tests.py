from pangolin.ir import *
import numpyro.handlers
import numpy as np
import pytest
import scipy.special
import jax
from .base import BackendTestBase


def rands_from_ranges(ranges):
    dims = np.random.choice([2, 5, 10])  # for matrices / vectors
    out = []
    for domain in ranges:
        if domain == "real":
            new = np.random.randn()
        elif domain == "positive":
            new = np.abs(np.random.randn())
        elif domain == "vector":
            new = np.random.randn(dims)
        elif domain == "matrix":
            new = np.random.randn(dims, dims)
        elif domain == "rectangular-matrix":
            new = np.random.randn(dims, dims + 2)
        elif domain == "positive-definite":
            factor = np.random.randn(dims, dims)
            new = factor @ factor.T
        elif isinstance(domain, tuple):
            lo, hi = domain
            new = lo + np.random.rand() * (hi - lo)
        else:
            raise NotImplementedError()
        out.append(new)
    return out


testdata = [
    (Add, lambda a, b: a + b, ["real", "real"]),
    (Sub, lambda a, b: a - b, ["real", "real"]),
    (Mul, lambda a, b: a * b, ["real", "real"]),
    (Div, lambda a, b: a / b, ["real", "real"]),
    (Pow, lambda a, b: a**b, ["positive", "real"]),
    (Abs, np.abs, ["real"]),
    (Minimum, np.minimum, ["real", "real"]),
    (Maximum, np.maximum, ["real", "real"]),
    (Cos, np.cos, ["real"]),
    (Cosh, np.cosh, ["real"]),
    (Sin, np.sin, ["real"]),
    (Sinh, np.sinh, ["real"]),
    (Tan, np.tan, ["real"]),
    (Tanh, np.tanh, ["real"]),
    (Arccos, np.arccos, [(-0.999, 0.999)]),
    (Arcsin, np.arcsin, [(-0.999, 0.999)]),
    (Arctan, np.arctan, ["real"]),
    (Arccosh, np.arccosh, [(1, 100)]),
    (Arcsinh, np.arcsinh, [(-100, 100)]),
    (Arctanh, np.arctanh, [(-0.999, 0.999)]),
    (Exp, np.exp, ["real"]),
    (InvLogit, scipy.special.expit, ["real"]),
    (Log, np.log, ["positive"]),
    (Loggamma, scipy.special.loggamma, ["positive"]),
    (Logit, scipy.special.logit, [(0, 1)]),
    (Step, lambda a: np.heaviside(a, 0.5), ["real"]),
    (Matmul, np.dot, ["vector", "vector"]),
    (Matmul, np.dot, ["vector", "matrix"]),
    (Matmul, np.dot, ["matrix", "vector"]),
    (Matmul, np.dot, ["matrix", "matrix"]),
    (Inv, np.linalg.inv, ["matrix"]),
    (Cholesky, np.linalg.cholesky, ["positive-definite"]),
    (Transpose, np.transpose, ["rectangular-matrix"]),
    (Identity, lambda a: a, ["real"]),
    (Diag, np.diag, ["matrix"]),
    (DiagMatrix, np.diag, ["vector"]),
    (Softmax, scipy.special.softmax, ["vector"]),
]


# Fixed cases are also differentiated by GradientTests. Unequal extrema avoid kinks.
fixed_testdata = (
    [
        (op(), [a, b], reference)
        for op, reference in [(Minimum, np.minimum), (Maximum, np.maximum)]
        for a, b in [(-1.3, 0.4), (0.4, -1.3)]
    ]
    + [
        (op(), [value], reference)
        for op, reference in [(Cosh, np.cosh), (Sinh, np.sinh), (Tanh, np.tanh)]
        for value in [-2.3, 0.0, 2.3]
    ]
    + [
        (Softmax(), [np.array(value)], scipy.special.softmax)
        for value in [[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0], [2.0, 2.0, 2.0], [0.7]]
    ]
    + [
        (
            Sum(axis),
            [np.arange(np.prod(shape)).reshape(shape) / 10 - 0.4],
            lambda x, axis=axis: np.sum(x, axis=axis),
        )
        for shape, axis in [
            ((3,), 0),
            ((3,), -1),
            ((2, 3), 0),
            ((2, 3), 1),
            ((2, 3), -1),
            ((2, 3), -2),
            ((2, 3, 4), 0),
            ((2, 3, 4), 1),
            ((2, 3, 4), 2),
            ((2, 3, 4), -2),
            ((2, 1, 3), 1),
        ]
    ]
    + [
        (
            Concatenate(axis),
            [np.arange(np.prod(shape)).reshape(shape) / 10 + i for i, shape in enumerate(shapes)],
            lambda *xs, axis=axis: np.concatenate(xs, axis=axis),
        )
        for axis, shapes in [
            (0, [(2,), (3,), (1,)]),
            (0, [(1, 3), (2, 3)]),
            (1, [(2, 1), (2, 3)]),
            (-1, [(2, 1), (2, 3)]),
            (-2, [(1, 3), (2, 3)]),
            (0, [(1, 2, 3), (2, 2, 3)]),
            (1, [(2, 1, 3), (2, 2, 3)]),
            (2, [(2, 3, 1), (2, 3, 2)]),
            (-2, [(2, 1, 3), (2, 2, 3)]),
            (1, [(2, 3)]),
        ]
    ]
)


index_cases = [
    ((), ()),
    ((1,), (0,)),
    ((1,), (-1,)),
    ((4,), (0,)),
    ((4,), (3,)),
    ((4,), (-1,)),
    ((4,), (-4,)),
    ((2, 3), (0, 0)),
    ((2, 3), (1, 2)),
    ((2, 3), (-2, -3)),
    ((2, 3), (-1, 1)),
    ((2, 3, 4), (1, 0, 2)),
    ((2, 3, 4), (0, -1, -1)),
    ((2, 3, 4), (-2, 1, -4)),
]


class DeterministicTests(BackendTestBase):
    """
    Intended to be used as a mixin
    """

    @pytest.mark.parametrize("pangolin_op, numpy_fun, ranges", testdata)
    def test_deterministic_op(self, pangolin_op, numpy_fun, ranges):
        for reps in range(1):
            inputs = rands_from_ranges(ranges)

            input_rvs = [RV(Constant(x)) for x in inputs]
            output_rv = RV(pangolin_op(), *input_rvs)

            output_pangolin = self.ancestor_sample_flat([output_rv], None)
            output_numpy = numpy_fun(*inputs)
            assert np.allclose(output_pangolin, output_numpy, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("op,values,reference", fixed_testdata)
    def test_deterministic_fixed_case(self, op, values, reference):
        output = RV(op, *(RV(Constant(v)) for v in values))
        [actual] = self.ancestor_sample_flat([output], None)
        expected = reference(*values)
        assert np.shape(actual) == output.shape == np.shape(expected)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    @pytest.mark.parametrize("op", [Minimum(), Maximum()])
    def test_extrema_equal_values(self, op):
        output = RV(op, RV(Constant(-0.3)), RV(Constant(-0.3)))
        [actual] = self.ancestor_sample_flat([output], None)
        np.testing.assert_allclose(actual, -0.3)

    @pytest.mark.parametrize("shape,indices", index_cases)
    def test_index(self, shape, indices):
        array = np.arange(np.prod(shape)).reshape(shape) / 10 - 0.3
        output = RV(Index(), RV(Constant(array)), *(RV(Constant(i)) for i in indices))
        [actual] = self.ancestor_sample_flat([output], None)
        assert np.shape(actual) == output.shape == ()
        np.testing.assert_allclose(actual, array[indices], rtol=2e-6, atol=2e-6)
