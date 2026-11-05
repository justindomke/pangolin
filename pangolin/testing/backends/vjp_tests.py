"""Explicit VJP compositions, evaluated as single Ops with numerical inputs.

References are analytical formulas and small NumPy calculations, independent of
backend autodiff. Inherit VJPTests and supply ancestor_sample_flat (and optionally
cast). This group requires higher-order VJPs; it does not skip unsupported cases.
"""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
import pytest
from scipy import special, stats

from pangolin import ir
from .base import BackendTestBase
from .truncated_tests import exp_bijector


class VJPTests(BackendTestBase):
    """Check nested differentiation and its composition with deterministic Ops."""

    def check_vjp(self, op: ir.Op, values: Sequence[ArrayLike], expected: ArrayLike):
        inputs = [ir.RV(ir.Constant(np.asarray(self.cast(v)))) for v in values]
        output = ir.RV(op, *inputs)
        [actual] = self.ancestor_sample_flat([output])
        assert np.shape(actual) == output.shape == np.shape(expected)
        assert np.all(np.isfinite(actual))
        np.testing.assert_allclose(actual, np.asarray(expected), rtol=3e-5, atol=3e-6)

    @pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
    def test_vjp_polynomial_derivative_orders(self, order):
        # Each new cotangent is prepended, shifting the original x one place right.
        op = ir.Pow()
        x, power = 1.3, 6.0
        values = [x, power]
        weights = [0.7, -1.2, 1.4, -0.6, 0.9]
        for level in range(order):
            op = ir.VJP(op, level)
            values.insert(0, weights[level])
        expected = np.prod(weights[:order]) * math.prod(range(7 - order, 7)) * x ** (6 - order)
        self.check_vjp(op, values, expected)

    @pytest.mark.parametrize("order", [1, 2, 3, 4])
    @pytest.mark.parametrize("base", [ir.Exp(), ir.Log()])
    def test_vjp_transcendental_derivative_orders(self, order, base):
        x, weight = 1.4, -0.8
        op, values = base, [x]
        for level in range(order):
            op = ir.VJP(op, level)
            values.insert(0, weight)
        derivative = (
            np.exp(x)
            if isinstance(base, ir.Exp)
            else (-1) ** (order - 1) * math.factorial(order - 1) / x**order
        )
        self.check_vjp(op, values, weight**order * derivative)

    @pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
    @pytest.mark.parametrize("value", [0.2, 1.3, 20.0])
    def test_vjp_loggamma_derivative_orders(self, order, value):
        op, values = ir.Loggamma(), [value]
        for level in range(order):
            op = ir.VJP(op, level)
            values.insert(0, -0.7)
        expected = (-0.7) ** order * special.polygamma(order - 1, value)
        self.check_vjp(op, values, expected)

    @pytest.mark.parametrize("argnum", [0, 1])
    def test_vjp_product_mixed_derivative(self, argnum):
        op = ir.VJP(ir.VJP(ir.Mul(), argnum), 2 - argnum)
        self.check_vjp(op, [-0.7, 1.3, 0.4, -1.1], -0.7 * 1.3)

    def test_vjp_differentiates_inner_cotangent(self):
        op = ir.VJP(ir.VJP(ir.Exp(), 0), 0)
        self.check_vjp(op, [-0.7, 1.3, 0.4], -0.7 * np.exp(0.4))

    def test_vjp_second_derivative_in_cotangent_is_zero(self):
        op = ir.VJP(ir.VJP(ir.VJP(ir.Exp(), 0), 0), 1)
        self.check_vjp(op, [1.1, -0.7, 1.3, 0.4], 0.0)

    @pytest.mark.parametrize("first", [0, 1, 2])
    @pytest.mark.parametrize("second", [0, 1, 2])
    def test_vjp_normal_log_prob_hessian(self, first, second):
        value, location, scale = 0.4, -0.3, 1.2
        r = value - location
        hessian = np.array(
            [
                [-1 / scale**2, 1 / scale**2, 2 * r / scale**3],
                [1 / scale**2, -1 / scale**2, -2 * r / scale**3],
                [2 * r / scale**3, -2 * r / scale**3, 1 / scale**2 - 3 * r**2 / scale**4],
            ]
        )
        op = ir.VJP(ir.VJP(ir.LogProb(ir.Normal()), first), second + 1)
        self.check_vjp(op, [-0.7, 1.3, value, location, scale], -0.7 * 1.3 * hessian[first, second])

    def test_vjp_normal_log_prob_third_scale_derivative(self):
        value, location, scale = 0.4, -0.3, 1.2
        op = ir.VJP(ir.VJP(ir.VJP(ir.LogProb(ir.Normal()), 2), 3), 4)
        expected = -2 / scale**3 + 12 * (value - location) ** 2 / scale**5
        self.check_vjp(op, [0.9, -0.7, 1.3, value, location, scale], 0.9 * -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("first", [0, 1, 2])
    @pytest.mark.parametrize("second", [0, 1, 2])
    def test_vjp_normal_cdf_hessian(self, first, second):
        value, location, scale = 0.4, -0.3, 1.2
        z = (value - location) / scale
        gradient_z = np.array([1.0, -1.0, -z]) / scale
        hessian_z = np.array([[0, 0, -1], [0, 0, 1], [-1, 1, 2 * z]]) / scale**2
        hessian = stats.norm.pdf(z) * (hessian_z - z * np.outer(gradient_z, gradient_z))
        op = ir.VJP(ir.VJP(ir.CDF(ir.Normal()), first), second + 1)
        self.check_vjp(op, [-0.7, 1.3, value, location, scale], -0.7 * 1.3 * hessian[first, second])

    @pytest.mark.parametrize("first", [0, 1, 2])
    @pytest.mark.parametrize("second", [0, 1, 2])
    def test_vjp_normal_quantile_hessian(self, first, second):
        probability, location, scale = 0.31, -0.3, 1.2
        z = stats.norm.ppf(probability)
        density = stats.norm.pdf(z)
        hessian = np.array(
            [
                [scale * z / density**2, 0, 1 / density],
                [0, 0, 0],
                [1 / density, 0, 0],
            ]
        )
        op = ir.VJP(ir.VJP(ir.Quantile(ir.Normal()), first), second + 1)
        self.check_vjp(
            op, [-0.7, 1.3, probability, location, scale], -0.7 * 1.3 * hessian[first, second]
        )

    @pytest.mark.parametrize("wrapper", [ir.CDF, ir.Quantile])
    def test_vjp_normal_probability_third_derivative(self, wrapper):
        location, scale = -0.3, 1.2
        value = 0.31 if wrapper is ir.Quantile else 0.4
        z = stats.norm.ppf(value) if wrapper is ir.Quantile else (value - location) / scale
        expected = (
            scale * (1 + 2 * z**2) / stats.norm.pdf(z) ** 3
            if wrapper is ir.Quantile
            else (z**2 - 1) * stats.norm.pdf(z) / scale**3
        )
        op = ir.VJP(ir.VJP(ir.VJP(wrapper(ir.Normal()), 0), 1), 2)
        self.check_vjp(op, [0.9, -0.7, 1.3, value, location, scale], 0.9 * -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("first", [0, 1])
    @pytest.mark.parametrize("second", [0, 1])
    @pytest.mark.parametrize("wrapper", [ir.CDF, ir.Quantile])
    def test_vjp_exponential_probability_hessian(self, first, second, wrapper):
        value, rate = 0.37, 1.4
        if wrapper is ir.CDF:
            hessian = np.exp(-rate * value) * np.array(
                [
                    [-(rate**2), 1 - rate * value],
                    [1 - rate * value, -(value**2)],
                ]
            )
        else:
            hessian = np.array(
                [
                    [1 / (rate * (1 - value) ** 2), -1 / (rate**2 * (1 - value))],
                    [-1 / (rate**2 * (1 - value)), -2 * np.log1p(-value) / rate**3],
                ]
            )
        op = ir.VJP(ir.VJP(wrapper(ir.Exponential()), first), second + 1)
        self.check_vjp(op, [-0.7, 1.3, value, rate], -0.7 * 1.3 * hessian[first, second])

    @pytest.mark.parametrize("outcome", [0, 1])
    @pytest.mark.parametrize("order", [2, 3])
    @pytest.mark.parametrize("base", [ir.Bernoulli(), ir.BernoulliLogit()])
    def test_vjp_discrete_log_mass_parameter_derivatives(self, outcome, order, base):
        parameter = 0.37
        op, values = ir.LogProb(base), [outcome, parameter]
        for level in range(order):
            op = ir.VJP(op, level + 1)
            values.insert(0, -0.8)
        if isinstance(base, ir.Bernoulli):
            derivative = (
                -outcome / parameter**2 - (1 - outcome) / (1 - parameter) ** 2
                if order == 2
                else 2 * outcome / parameter**3 - 2 * (1 - outcome) / (1 - parameter) ** 3
            )
        else:
            p = special.expit(parameter)
            derivative = -p * (1 - p) * (1 if order == 2 else 1 - 2 * p)
        self.check_vjp(op, values, (-0.8) ** order * derivative)

    @pytest.mark.parametrize("first", [1, 2])
    @pytest.mark.parametrize("second", [1, 2])
    def test_vjp_beta_log_prob_shape_hessian(self, first, second):
        alpha, beta = 1.7, 2.3
        expected = special.polygamma(1, alpha + beta)
        if first == second:
            expected -= special.polygamma(1, alpha if first == 1 else beta)
        op = ir.VJP(ir.VJP(ir.LogProb(ir.Beta()), first), second + 1)
        self.check_vjp(op, [-0.7, 1.3, 0.4, alpha, beta], -0.7 * 1.3 * expected)

    def test_vjp_beta_cdf_second_value_derivative(self):
        value, alpha, beta = 0.4, 1.7, 2.3
        expected = stats.beta.pdf(value, alpha, beta) * (
            (alpha - 1) / value - (beta - 1) / (1 - value)
        )
        op = ir.VJP(ir.VJP(ir.CDF(ir.Beta()), 0), 1)
        self.check_vjp(op, [-0.7, 1.3, value, alpha, beta], -0.7 * 1.3 * expected)

    @pytest.mark.parametrize(
        "base,values",
        [
            (ir.Beta(), [-0.3, 1.7, 2.3]),
            (ir.Beta(), [1.3, 1.7, 2.3]),
            (ir.Exponential(), [-1000.0, 1.4]),
            (ir.Uniform(), [-1000.0, -0.3, 1.2]),
            (ir.Uniform(), [1000.0, -0.3, 1.2]),
        ],
    )
    def test_vjp_cdf_outside_support(self, base, values):
        first = ir.VJP(ir.CDF(base), 0)
        self.check_vjp(first, [-0.7, *values], 0.0)
        self.check_vjp(ir.VJP(first, 1), [1.3, -0.7, *values], 0.0)

    @pytest.mark.parametrize("first", [0, 1])
    @pytest.mark.parametrize("second", [0, 1])
    def test_vjp_multivariate_log_prob_hessian_vector_product(self, first, second):
        value, mean = np.array([0.4, -0.7]), np.array([-0.3, 0.2])
        covariance = np.array([[1.7, 0.4], [0.4, 1.2]])
        direction = np.array([0.3, -1.2])
        expected = (1 if first != second else -1) * 1.3 * np.linalg.solve(covariance, direction)
        op = ir.VJP(ir.VJP(ir.LogProb(ir.MultiNormal()), first), second + 1)
        self.check_vjp(op, [direction, 1.3, value, mean, covariance], expected)

    def test_vjp_matrix_product_mixed_derivative(self):
        left = np.arange(6).reshape(2, 3) / 7 - 0.3
        right = np.arange(12).reshape(3, 4) / 9 - 0.5
        weight = np.arange(8).reshape(2, 4) / 5 - 0.8
        direction = np.array([[0.4, -1.1, 0.7], [-0.3, 0.2, 1.3]])
        op = ir.VJP(ir.VJP(ir.Matmul(), 0), 2)
        self.check_vjp(op, [direction, weight, left, right], direction.T @ weight)

    def test_vjp_matrix_product_inner_cotangent_derivative(self):
        left = np.arange(6).reshape(2, 3) / 7
        right = np.arange(12).reshape(3, 4) / 9
        weight = np.arange(8).reshape(2, 4) / 5
        direction = np.array([[0.4, -1.1, 0.7], [-0.3, 0.2, 1.3]])
        op = ir.VJP(ir.VJP(ir.Matmul(), 0), 0)
        self.check_vjp(op, [direction, weight, left, right], direction @ right)

    def test_vjp_matrix_inverse_hessian_vector_product(self):
        matrix = np.array([[1.7, 0.2], [-0.3, 1.2]])
        weight = np.array([[0.4, -1.1], [0.7, 0.3]])
        direction = np.array([[-0.2, 0.8], [0.5, -0.6]])
        inverse_transpose = np.linalg.inv(matrix).T
        a = inverse_transpose
        expected = a @ direction.T @ a @ weight @ a + a @ weight @ a @ direction.T @ a
        op = ir.VJP(ir.VJP(ir.Inv(), 0), 1)
        self.check_vjp(op, [direction, weight, matrix], expected)

    def test_vjp_sum_inner_cotangent_derivative(self):
        values = np.arange(6).reshape(2, 3) / 7
        direction = np.array([[0.4, -1.1, 0.7], [-0.3, 0.2, 1.3]])
        op = ir.VJP(ir.VJP(ir.Sum(1), 0), 0)
        self.check_vjp(op, [direction, [0.3, -1.2], values], direction.sum(axis=1))

    def test_vjp_softmax_hessian_vector_product(self):
        value = np.array([0.4, -0.7, 1.1])
        weight, direction = np.array([0.3, -1.2, 0.7]), np.array([-0.5, 0.4, 1.3])
        p = special.softmax(value)
        g = p * (weight - p @ weight)
        hessian = np.diag(g) - np.outer(g, p) - np.outer(p, g)
        op = ir.VJP(ir.VJP(ir.Softmax(), 0), 1)
        self.check_vjp(op, [direction, weight, value], hessian @ direction)

    def test_vjp_softmax_inner_cotangent_derivative(self):
        value = np.array([0.4, -0.7, 1.1])
        weight, direction = np.array([0.3, -1.2, 0.7]), np.array([-0.5, 0.4, 1.3])
        p = special.softmax(value)
        op = ir.VJP(ir.VJP(ir.Softmax(), 0), 0)
        self.check_vjp(op, [direction, weight, value], p * (direction - p @ direction))

    def test_vjp_repeated_gather_indices_accumulate(self):
        gather = ir.VMap(ir.Index(), (None, 0))
        op = ir.VJP(gather, 0)
        self.check_vjp(
            op, [[0.3, -1.2, 0.7, 1.1], [2.0, 3.0, 4.0], [1, 0, 1, -1]], [-1.2, 1.0, 1.1]
        )

    @pytest.mark.parametrize("first", [0, 1])
    @pytest.mark.parametrize("second", [0, 1])
    def test_vjp_composite_repeated_and_shared_inputs(self, first, second):
        # f(x, y) = x*x + x*y + exp(y), including two uses of input x in one Op.
        base = ir.Composite(
            2,
            [ir.Mul(), ir.Mul(), ir.Add(), ir.Exp(), ir.Add()],
            [[0, 0], [0, 1], [2, 3], [1], [4, 5]],
        )
        op = ir.VJP(ir.VJP(base, first), second + 1)
        hessian = np.array([[2, 1], [1, np.exp(-0.3)]])
        self.check_vjp(op, [-0.7, 1.3, 0.4, -0.3], -0.7 * 1.3 * hessian[first, second])

    def test_vjp_composite_unused_input_has_zero_gradient(self):
        base = ir.Composite(2, [ir.Exp()], [[0]])
        self.check_vjp(ir.VJP(base, 1), [-0.7, 0.4, np.ones((2, 3))], np.zeros((2, 3)))

    @pytest.mark.parametrize("argnum", [0, 1])
    def test_vjp_composite_containing_a_score(self, argnum):
        # f(x, s) = d/dx log Normal(x | 0.3, s) = -(x-0.3)/s**2.
        base = ir.Composite(
            2,
            [ir.Constant(1.0), ir.Constant(0.3), ir.VJP(ir.LogProb(ir.Normal()), 0)],
            [[], [], [2, 0, 3, 1]],
        )
        op = ir.VJP(base, argnum)
        expected = -1 / 1.2**2 if argnum == 0 else 2 * (0.4 - 0.3) / 1.2**3
        self.check_vjp(op, [-0.7, 0.4, 1.2], -0.7 * expected)

    @pytest.mark.parametrize("argnum", [0, 1])
    def test_vjp_likelihood_parameterized_by_a_score(self, argnum):
        # Normal(y | d/dx log Normal(x | m, s), noise).
        base = ir.Composite(
            5,
            [ir.Constant(1.0), ir.VJP(ir.LogProb(ir.Normal()), 0), ir.LogProb(ir.Normal())],
            [[], [5, 1, 2, 3], [0, 6, 4]],
        )
        y, x, m, s, noise = 0.7, 0.4, -0.3, 1.2, 0.8
        score = -(x - m) / s**2
        expected = (y - score) / noise**2 * (-1 if argnum == 0 else 1) / s**2
        self.check_vjp(ir.VJP(base, argnum + 1), [-0.7, y, x, m, s, noise], -0.7 * expected)

    @pytest.mark.parametrize("first", [1, 2])
    @pytest.mark.parametrize("second", [1, 2])
    def test_vjp_score_likelihood_hessian(self, first, second):
        base = ir.Composite(
            5,
            [ir.Constant(1.0), ir.VJP(ir.LogProb(ir.Normal()), 0), ir.LogProb(ir.Normal())],
            [[], [5, 1, 2, 3], [0, 6, 4]],
        )
        op = ir.VJP(ir.VJP(base, first), second + 1)
        expected = (-1 if first == second else 1) / (1.2**4 * 0.8**2)
        self.check_vjp(op, [-0.7, 1.3, 0.7, 0.4, -0.3, 1.2, 0.8], -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("quantile_first", [False, True])
    @pytest.mark.parametrize("argnum", [0, 1, 2])
    def test_vjp_cdf_quantile_inverse_composition(self, quantile_first, argnum):
        first, second = (ir.Quantile, ir.CDF) if quantile_first else (ir.CDF, ir.Quantile)
        base = ir.Composite(3, [first(ir.Normal()), second(ir.Normal())], [[0, 1, 2], [3, 1, 2]])
        value = 0.31 if quantile_first else 0.4
        self.check_vjp(ir.VJP(base, argnum), [-0.7, value, -0.3, 1.2], -0.7 if argnum == 0 else 0.0)
        self.check_vjp(ir.VJP(ir.VJP(base, argnum), argnum + 1), [1.3, -0.7, value, -0.3, 1.2], 0.0)

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_vjp_vmap_nonleading_axis_mixed_derivative(self, axis):
        x = np.array([[0.2, -0.4], [0.7, 1.1], [-0.3, 0.5]])
        weight = np.array([[0.3, -1.2], [0.7, 0.4], [-0.5, 1.3]])
        direction = np.array([[0.2, 0.8], [-0.4, 0.3], [1.1, -0.7]])
        base = ir.VMap(ir.VMap(ir.Mul(), (0, None)), (axis, None))
        op = ir.VJP(ir.VJP(base, 0), 2)
        self.check_vjp(
            op,
            [np.moveaxis(direction, 0, axis), weight, np.moveaxis(x, 0, axis), 1.4],
            np.sum(direction * weight),
        )

    def test_vjp_vmap_unmapped_input_accumulates(self):
        base = ir.VMap(ir.Exp(), (None,), 4)
        op = ir.VJP(ir.VJP(base, 0), 1)
        weight = np.array([0.3, -1.2, 0.7, 1.1])
        self.check_vjp(op, [-0.7, weight, 0.4], -0.7 * weight.sum() * np.exp(0.4))

    def test_vjp_zero_array_cotangent_preserves_input_shape(self):
        base = ir.VMap(ir.Mul(), (0, None))
        self.check_vjp(ir.VJP(base, 0), [np.zeros(3), [0.3, -0.7, 1.1], 1.2], np.zeros(3))
        self.check_vjp(ir.VJP(base, 1), [np.zeros(3), [0.3, -0.7, 1.1], 1.2], 0.0)

    def test_vjp_vmap_of_nested_vjp(self):
        base = ir.VJP(ir.VJP(ir.Exp(), 0), 1)
        op = ir.VMap(base, (0, None, 0))
        x, weight = np.array([0.4, -0.3, 1.1]), np.array([0.3, -1.2, 0.7])
        self.check_vjp(op, [weight, 1.3, x], weight * 1.3 * np.exp(x))

    def test_vjp_vmap_score_hessian_vector_product(self):
        base = ir.VMap(ir.VJP(ir.LogProb(ir.Normal()), 0), (None, 0, None, None))
        op = ir.VJP(base, 1)
        values, weight = np.array([0.4, -0.3, 1.1]), np.array([0.3, -1.2, 0.7])
        self.check_vjp(op, [weight, 1.3, values, 0.2, 1.4], -weight * 1.3 / 1.4**2)

    def test_vjp_log_prob_vmap_hessian_vector_product(self):
        base = ir.LogProb(ir.VMap(ir.Normal(), (0, None)))
        op = ir.VJP(ir.VJP(base, 0), 1)
        value = np.array([0.4, -0.3, 1.1])
        direction = np.array([0.3, -1.2, 0.7])
        self.check_vjp(
            op, [direction, 1.3, value, [0.2, 0.3, -0.1], 1.4], -1.3 * direction / 1.4**2
        )

    @pytest.mark.parametrize("length", [1, 4])
    @pytest.mark.parametrize("argnum", [0, 1])
    def test_vjp_scan_cumulative_sum(self, length, argnum):
        weight = np.array([0.3, -1.2, 0.7, 1.1])[:length]
        increments = np.linspace(0.2, 0.8, length)
        base = ir.Scan(ir.Add(), length, (0,))
        expected = weight.sum() if argnum == 0 else np.cumsum(weight[::-1])[::-1]
        self.check_vjp(ir.VJP(base, argnum), [weight, -0.4, increments], expected)

    def test_vjp_scan_mixed_start_and_increments(self):
        rates = np.array([0.7, -0.4, 1.2])
        weight = np.array([0.3, -1.2, 0.7])
        op = ir.VJP(ir.VJP(ir.Scan(ir.Mul(), 3, (0,)), 0), 2)
        expected = np.array(
            [
                sum(weight[t] * np.prod(np.delete(rates[: t + 1], j)) for t in range(j, 3))
                for j in range(3)
            ]
        )
        self.check_vjp(op, [-0.7, weight, 0.4, rates], -0.7 * expected)

    @pytest.mark.parametrize("rates", [[0.7, -0.4, 1.2], [0.7, 0.0, 1.2]])
    def test_vjp_scan_product_hessian_vector_product(self, rates):
        # Products, rather than division by rates, also cover a zero increment.
        rates = np.asarray(rates)
        weight, direction, start = np.array([0.3, -1.2, 0.7]), np.array([-0.4, 0.2, 1.1]), 0.8
        hessian = np.zeros((3, 3))
        for j in range(3):
            for k in range(3):
                if j != k:
                    hessian[j, k] = start * sum(
                        weight[t] * np.prod(np.delete(rates[: t + 1], [j, k]))
                        for t in range(max(j, k), 3)
                    )
        op = ir.VJP(ir.VJP(ir.Scan(ir.Mul(), 3, (0,)), 1), 2)
        self.check_vjp(op, [direction, weight, start, rates], hessian @ direction)

    def test_vjp_scan_of_scores(self):
        # Each score multiplies the preceding cotangent by (value-location)/scale**2.
        op = ir.Scan(ir.VJP(ir.LogProb(ir.Normal()), 1), 3, (0, None, None))
        value, location, scale, start = np.array([0.4, -0.3, 1.1]), 0.2, 1.4, -0.7
        self.check_vjp(
            op, [start, value, location, scale], start * np.cumprod((value - location) / scale**2)
        )

    def test_vjp_through_scan_of_scores(self):
        base = ir.Scan(ir.VJP(ir.LogProb(ir.Normal()), 1), 3, (0, None, None))
        value, location, scale, start = np.array([0.4, -0.3, 1.1]), 0.2, 1.4, -0.7
        weight = np.array([0.3, -1.2, 0.7])
        rates = (value - location) / scale**2
        expected = (
            -start
            / scale**2
            * sum(
                weight[t] * sum(np.prod(np.delete(rates[: t + 1], j)) for j in range(t + 1))
                for t in range(3)
            )
        )
        self.check_vjp(ir.VJP(base, 2), [weight, start, value, location, scale], expected)

    def test_vjp_scan_of_quantiles_hessian_vector_product(self):
        # x[t] = x[t-1] + 1.2*Phi^-1(p[t]).
        step = ir.Composite(2, [ir.Constant(1.2), ir.Quantile(ir.Normal())], [[], [1, 0, 2]])
        base = ir.Scan(step, 3, (0,))
        op = ir.VJP(ir.VJP(base, 1), 2)
        probabilities = np.array([0.2, 0.4, 0.7])
        weight, direction = np.array([0.3, -1.2, 0.7]), np.array([-0.4, 0.2, 1.1])
        z = stats.norm.ppf(probabilities)
        expected = direction * np.cumsum(weight[::-1])[::-1] * 1.2 * z / stats.norm.pdf(z) ** 2
        self.check_vjp(op, [direction, weight, -0.3, probabilities], expected)

    def test_vjp_scan_of_cdfs_hessian_vector_product(self):
        # x[t] = x[t-1] + Phi(value[t]).
        step = ir.Composite(
            2,
            [ir.Constant(0.0), ir.Constant(1.0), ir.CDF(ir.Normal()), ir.Add()],
            [[], [], [1, 2, 3], [0, 4]],
        )
        base = ir.Scan(step, 3, (0,))
        op = ir.VJP(ir.VJP(base, 1), 2)
        values = np.array([0.4, -0.3, 1.1])
        weight, direction = np.array([0.3, -1.2, 0.7]), np.array([-0.4, 0.2, 1.1])
        expected = -direction * np.cumsum(weight[::-1])[::-1] * values * stats.norm.pdf(values)
        self.check_vjp(op, [direction, weight, -0.3, values], expected)

    @pytest.mark.parametrize("argnum", [0, 1])
    def test_vjp_nested_scans(self, argnum):
        # Each row starts from entry zero of the previous row, then cumulatively adds its inputs.
        step = ir.Composite(
            2, [ir.Constant(0), ir.Index(), ir.Scan(ir.Add(), 2, (0,))], [[], [0, 2], [3, 1]]
        )
        base = ir.Scan(step, 3, (0,))
        weight = np.array([[0.3, -1.2], [0.7, 1.1], [-0.5, 0.4]])
        increments = np.array([[0.4, -0.2], [0.3, 0.7], [-0.1, 0.5]])
        expected = (
            np.array([weight.sum(), 0.0])
            if argnum == 0
            else np.column_stack([np.cumsum(weight.sum(axis=1)[::-1])[::-1], weight[:, 1]])
        )
        self.check_vjp(ir.VJP(base, argnum), [weight, [0.2, -0.4], increments], expected)

    @pytest.mark.parametrize("map_outside", [False, True])
    def test_vjp_scan_vmap_start_derivative(self, map_outside):
        start, rates = np.array([0.4, -0.3]), np.array([[0.7, 0.8], [-0.4, 0.6], [1.2, -0.5]])
        weight = np.array([[0.3, -1.2], [0.7, 1.1], [-0.5, 0.4]])
        if map_outside:
            base = ir.VMap(ir.Scan(ir.Mul(), 3, (0,)), (0, 1))
            cotangent = weight.T
        else:
            base = ir.Scan(ir.VMap(ir.Mul(), (0, 0)), 3, (0,))
            cotangent = weight
        expected = np.sum(weight * np.cumprod(rates, axis=0), axis=0)
        self.check_vjp(ir.VJP(base, 0), [cotangent, start, rates], expected)

    def test_vjp_log_prob_random_walk_path_hessian(self):
        base = ir.LogProb(ir.Scan(ir.Normal(), 3, (None,)))
        op = ir.VJP(ir.VJP(base, 0), 1)
        direction = np.array([0.3, -1.2, 0.7])
        differences = np.eye(3) - np.eye(3, k=-1)
        expected = -1.3 * differences.T @ differences @ direction / 1.4**2
        self.check_vjp(op, [direction, 1.3, [0.4, -0.3, 1.1], 0.2, 1.4], expected)

    def test_vjp_log_prob_random_walk_shared_scale_hessian(self):
        base = ir.LogProb(ir.Scan(ir.Normal(), 3, (None,)))
        op = ir.VJP(ir.VJP(base, 2), 3)
        values, start, scale = np.array([0.4, -0.3, 1.1]), 0.2, 1.4
        residuals = np.diff(np.r_[start, values])
        expected = 3 / scale**2 - 3 * np.sum(residuals**2) / scale**4
        self.check_vjp(op, [-0.7, 1.3, values, start, scale], -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("decreasing", [False, True])
    def test_vjp_bijected_log_prob_value_hessian(self, decreasing):
        base = ir.Bijected(ir.Normal(), exp_bijector(decreasing))
        op = ir.VJP(ir.VJP(ir.LogProb(base), 0), 1)
        value, location, scale = (-1.7 if decreasing else 1.7), -0.3, 1.2
        expected = (1 + (np.log(abs(value)) - location - 1) / scale**2) / value**2
        self.check_vjp(op, [-0.7, 1.3, value, location, scale], -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("decreasing", [False, True])
    def test_vjp_bijected_cdf_value_hessian(self, decreasing):
        base = ir.Bijected(ir.Normal(), exp_bijector(decreasing))
        op = ir.VJP(ir.VJP(ir.CDF(base), 0), 1)
        value, location, scale = (-1.7 if decreasing else 1.7), -0.3, 1.2
        z = (np.log(abs(value)) - location) / scale
        expected = (
            (1 if decreasing else -1) * stats.norm.pdf(z) * (1 + z / scale) / (scale * value**2)
        )
        self.check_vjp(op, [-0.7, 1.3, value, location, scale], -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("decreasing", [False, True])
    def test_vjp_bijected_quantile_probability_hessian(self, decreasing):
        base = ir.Bijected(ir.Normal(), exp_bijector(decreasing))
        op = ir.VJP(ir.VJP(ir.Quantile(base), 0), 1)
        probability, location, scale = 0.31, -0.3, 1.2
        z = stats.norm.ppf(1 - probability if decreasing else probability)
        value = (-1 if decreasing else 1) * np.exp(location + scale * z)
        expected = value * (scale**2 + scale * z) / stats.norm.pdf(z) ** 2
        self.check_vjp(op, [-0.7, 1.3, probability, location, scale], -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("a", [-1.2, 1.2])
    @pytest.mark.parametrize("wrapper", [ir.LogProb, ir.Quantile])
    def test_vjp_parametric_bijector_mixed_derivative(self, a, wrapper):
        # y = a*x+b. Both orientations depend on a through an explicit sign Op.
        bijector = ir.Bijector(
            ir.Composite(3, [ir.Mul(), ir.Add()], [[0, 1], [3, 2]]),
            ir.Composite(3, [ir.Sub(), ir.Div()], [[0, 2], [3, 1]]),
            ir.Composite(4, [ir.Abs(), ir.Log()], [[2], [4]]),
            n_biject_params=2,
            sign=ir.Composite(2, [ir.Abs(), ir.Div()], [[0], [0, 2]]),
        )
        value, b, location, scale = 0.31, 0.7, -0.3, 1.4
        if wrapper is ir.LogProb:
            expected = (2 * (value - b) - a * location) / (a**3 * scale**2)
        else:
            expected = np.sign(a) * scale / stats.norm.pdf(stats.norm.ppf(value))
        op = ir.VJP(ir.VJP(wrapper(ir.Bijected(ir.Normal(), bijector)), 0), 2)
        self.check_vjp(op, [-0.7, 1.3, value, a, b, location, scale], -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("first", [1, 2])
    @pytest.mark.parametrize("second", [1, 2])
    def test_vjp_truncated_uniform_bound_hessian(self, first, second):
        base = ir.Truncated(ir.Uniform())
        op = ir.VJP(ir.VJP(ir.LogProb(base), first), second + 1)
        lo, hi = 0.2, 0.8
        expected = (1 if first == second else -1) / (hi - lo) ** 2
        self.check_vjp(op, [-0.7, 1.3, 0.4, lo, hi, -0.3, 1.2], -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("bound", [1, 2])
    def test_vjp_truncated_uniform_quantile_mixed_derivative(self, bound):
        op = ir.VJP(ir.VJP(ir.Quantile(ir.Truncated(ir.Uniform())), 0), bound + 1)
        expected = -1 if bound == 1 else 1
        self.check_vjp(op, [-0.7, 1.3, 0.31, 0.2, 0.8, -0.3, 1.2], -0.7 * 1.3 * expected)

    @pytest.mark.parametrize("wrapper", [ir.LogProb, ir.CDF, ir.Quantile])
    @pytest.mark.parametrize("bound", [3, 4])
    def test_vjp_truncated_uniform_cancels_base_bound_dependence(self, wrapper, bound):
        op = ir.VJP(wrapper(ir.Truncated(ir.Uniform())), bound)
        self.check_vjp(op, [-0.7, 0.4, 0.2, 0.8, -0.3, 1.2], 0.0)

    @pytest.mark.parametrize("first", [1, 2])
    @pytest.mark.parametrize("second", [1, 2])
    def test_vjp_truncated_normal_normalizer_hessian(self, first, second):
        lo, hi, location, scale = -1.1, 1.7, -0.3, 1.2
        dist = stats.norm(location, scale)
        mass = dist.cdf(hi) - dist.cdf(lo)
        flo, fhi = stats.norm.pdf(lo, location, scale), stats.norm.pdf(hi, location, scale)
        hessian = np.array(
            [
                [-(lo - location) / scale**2 * flo / mass + flo**2 / mass**2, -flo * fhi / mass**2],
                [-flo * fhi / mass**2, (hi - location) / scale**2 * fhi / mass + fhi**2 / mass**2],
            ]
        )
        op = ir.VJP(ir.VJP(ir.LogProb(ir.Truncated(ir.Normal())), first), second + 1)
        self.check_vjp(
            op,
            [-0.7, 1.3, 0.4, lo, hi, location, scale],
            -0.7 * 1.3 * hessian[first - 1, second - 1],
        )

    @pytest.mark.parametrize(
        "lower,upper", [(False, False), (True, False), (False, True), (True, True)]
    )
    def test_vjp_truncated_normal_quantile_hessian(self, lower, upper):
        probability, lo, hi, location, scale = 0.31, -1.1, 1.7, -0.3, 1.2
        dist = stats.norm(location, scale)
        a, b = (dist.cdf(lo) if lower else 0.0), (dist.cdf(hi) if upper else 1.0)
        mass = b - a
        value = dist.ppf(a + probability * mass)
        expected = (
            (value - location) / scale**2 * (mass / stats.norm.pdf(value, location, scale)) ** 2
        )
        op = ir.VJP(ir.VJP(ir.Quantile(ir.Truncated(ir.Normal(), lower=lower, upper=upper)), 0), 1)
        values = [probability, *([lo] if lower else []), *([hi] if upper else []), location, scale]
        self.check_vjp(op, [-0.7, 1.3, *values], -0.7 * 1.3 * expected)

    def test_vjp_truncated_bijected_quantile_hessian(self):
        probability, lo, hi, location, scale = 0.31, 0.4, 2.1, -0.3, 1.2
        dist = stats.norm(location, scale)
        mass = dist.cdf(np.log(hi)) - dist.cdf(np.log(lo))
        x = dist.ppf(dist.cdf(np.log(lo)) + probability * mass)
        expected = (
            np.exp(x)
            * (mass / stats.norm.pdf(x, location, scale)) ** 2
            * (1 + (x - location) / scale**2)
        )
        base = ir.Truncated(ir.Bijected(ir.Normal(), exp_bijector()))
        op = ir.VJP(ir.VJP(ir.Quantile(base), 0), 1)
        self.check_vjp(op, [-0.7, 1.3, probability, lo, hi, location, scale], -0.7 * 1.3 * expected)
