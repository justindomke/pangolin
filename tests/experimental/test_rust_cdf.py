"""CDF values, endpoint conventions, higher derivatives, and composition."""

import math
import numpy as np
import pytest
from scipy import integrate, special, stats

pytest.importorskip("_pangolin_rust")
from pangolin import ir
from pangolin.experimental import rust_backend as rust


def evaluate(op, values):
    inputs = [ir.RV(ir.Constant(v)) for v in values]
    [value] = rust.ancestor_sample_flat([ir.RV(op, *inputs)])
    return value


@pytest.mark.parametrize(
    "op, parents, reference",
    [
        (ir.Normal(), [0.7, 1.3], stats.norm(0.7, 1.3)),
        (ir.NormalPrec(), [0.7, 2.3], stats.norm(0.7, 1 / np.sqrt(2.3))),
        (ir.Lognormal(), [0.3, 0.8], stats.lognorm(0.8, scale=np.exp(0.3))),
        (ir.Cauchy(), [-0.7, 1.3], stats.cauchy(-0.7, 1.3)),
        (ir.Bernoulli(), [0.3], stats.bernoulli(0.3)),
        (ir.BernoulliLogit(), [1.3], stats.bernoulli(special.expit(1.3))),
        (ir.Binomial(), [13, 0.37], stats.binom(13, 0.37)),
        (
            ir.Categorical(),
            [[0.1, 0.2, 0.7]],
            stats.rv_discrete(values=(np.arange(3), [0.1, 0.2, 0.7])),
        ),
        (ir.Uniform(), [-0.4, 1.3], stats.uniform(-0.4, 1.7)),
        (ir.Beta(), [0.3, 4.7], stats.beta(0.3, 4.7)),
        (ir.Exponential(), [1.7], stats.expon(scale=1 / 1.7)),
        (ir.Gamma(), [0.3, 1.7], stats.gamma(0.3, scale=1 / 1.7)),
        (ir.Poisson(), [17.3], stats.poisson(17.3)),
        (ir.BetaBinomial(), [17, 0.3, 4.7], stats.betabinom(17, 0.3, 4.7)),
        (ir.StudentT(), [1.3, -0.7, 2.3], stats.t(1.3, -0.7, 2.3)),
    ],
)
def test_all_scalar_cdfs_across_support(op, parents, reference):
    values = [-np.inf, -1000, -1, 0, 0.1, 0.5, 1, 2, 1000, np.inf]
    values += list(reference.ppf([1e-6, 0.01, 0.25, 0.75, 0.99, 1 - 1e-6]))
    if op.discrete:
        values += [
            v + offset for v in reference.ppf([0.01, 0.5, 0.99]) for offset in [-0.5, 0, 0.5]
        ]
    for value in values:
        actual = evaluate(ir.CDF(op), [value, *parents])
        np.testing.assert_allclose(actual, reference.cdf(value), rtol=2e-9, atol=2e-12)


@pytest.mark.parametrize(
    "op, parents, argnum, expected",
    [
        (ir.Beta(), [0.37, 1.7, 1.0], 1, lambda k: 0.37**1.7 * np.log(0.37) ** k),
        (
            ir.BetaBinomial(),
            [0.3, 1, 1.7, 2.3],
            2,
            lambda k: (-1) ** k * math.factorial(k) * 2.3 / 4.0 ** (k + 1),
        ),
        (ir.Poisson(), [0.3, 1.7], 1, lambda k: (-1) ** k * np.exp(-1.7)),
        (
            ir.Binomial(),
            [0.3, 7, 0.37],
            2,
            lambda k: (-1) ** k * math.factorial(7) / math.factorial(7 - k) * 0.63 ** (7 - k),
        ),
    ],
)
def test_repeated_cdf_parameter_derivatives(op, parents, argnum, expected):
    derivative = ir.CDF(op)
    values = parents
    for order in range(1, 5):
        derivative = ir.VJP(derivative, argnum)
        values = [1.0, *values]
        actual = evaluate(derivative, values)
        np.testing.assert_allclose(actual, expected(order), rtol=2e-8, atol=2e-10)
        argnum += 1


@pytest.mark.parametrize("probability", [0.0, 1.0])
@pytest.mark.parametrize("count", [1, 3, 7])
def test_binomial_cdf_derivatives_at_probability_endpoints(probability, count):
    op = ir.CDF(ir.Binomial())
    values = [0.3, count, probability]
    for order in range(1, count + 2):
        op = ir.VJP(op, order + 1)
        values = [1.0, *values]
        expected = (
            0.0
            if order > count
            else (-1) ** order
            * math.factorial(count)
            / math.factorial(count - order)
            * (1 - probability) ** (count - order)
        )
        np.testing.assert_allclose(evaluate(op, values), expected, atol=1e-10)


@pytest.mark.parametrize(
    "op, values, reference",
    [
        (
            ir.Beta(),
            [0.37, 1.7, 2.3],
            lambda x, a, b: stats.beta.pdf(x, a, b)
            * (np.log(x) - special.digamma(a) + special.digamma(a + b)),
        ),
        (
            ir.Gamma(),
            [0.73, 1.7, 2.3],
            lambda x, a, b: stats.gamma.pdf(x, a, scale=1 / b)
            * (np.log(b * x) - special.digamma(a)),
        ),
    ],
)
def test_mixed_value_shape_cdf_derivatives_in_both_orders(op, values, reference):
    expected = reference(*values)
    for first, second in [(0, 1), (1, 0)]:
        derivative = ir.VJP(ir.VJP(ir.CDF(op), first), second + 1)
        np.testing.assert_allclose(evaluate(derivative, [1.0, 1.0, *values]), expected, rtol=2e-9)


@pytest.mark.parametrize("x", [-10.0, -0.7, 0.0, 0.7, 10.0])
@pytest.mark.parametrize("df", [0.3, 1.0, 2.7, 30.0])
def test_student_cdf_third_value_derivative(x, df):
    op = ir.CDF(ir.StudentT())
    values = [x, df, 0.0, 1.0]
    for order in range(3):
        op = ir.VJP(op, order)
        values = [1.0, *values]
    expected = stats.t.pdf(x, df) * (df + 1) * ((df + 2) * x * x - df) / (df + x * x) ** 2
    np.testing.assert_allclose(evaluate(op, values), expected, rtol=2e-8, atol=2e-10)


def test_joint_vmap_cdf_and_mixed_derivative_at_two_zero_factors():
    op = ir.CDF(ir.VMap(ir.Bernoulli(), (0,), 2))
    np.testing.assert_equal(evaluate(op, [np.zeros(2), [1.0, 1.0]]), 0.0)
    first = ir.VJP(op, 1)
    np.testing.assert_array_equal(evaluate(first, [1.0, np.zeros(2), [1.0, 1.0]]), [0.0, 0.0])
    second = ir.VJP(first, 2)
    np.testing.assert_allclose(
        evaluate(second, [[1.0, 0.0], 1.0, np.zeros(2), [1.0, 1.0]]), [0.0, 1.0]
    )


def test_nested_joint_vmap_cdf_nonleading_shared_parameter_axes():
    base = ir.VMap(ir.Gamma(), (None, 0), 3)
    op = ir.CDF(ir.VMap(base, (0, 1), 2))
    x = np.array([[0.3, 0.7, 1.1], [0.4, 0.8, 1.3]])
    shapes = np.array([1.3, 2.7])
    rates = np.array([[1.0, 2.0], [1.3, 2.3], [1.7, 2.7]])
    expected = np.prod(stats.gamma(shapes[:, None], scale=1 / rates.T).cdf(x))
    np.testing.assert_allclose(evaluate(op, [x, shapes, rates]), expected, rtol=1e-10)
    inputs = [ir.RV(ir.Constant(v)) for v in [x, shapes, rates]]
    value, gradients = rust.value_and_grad(ir.RV(op, *inputs), inputs, [x, shapes, rates])
    dist = stats.gamma(shapes[:, None], scale=1 / rates.T)
    cdfs, pdfs = dist.cdf(x), stats.gamma.pdf(x, shapes[:, None], scale=1 / rates.T)
    np.testing.assert_allclose(value, expected)
    np.testing.assert_allclose(gradients[0], expected * pdfs / cdfs, rtol=1e-9)
    np.testing.assert_allclose(gradients[2], (expected * pdfs / cdfs * x / rates.T).T, rtol=1e-9)

    def reference(a):
        return np.prod(stats.gamma(a[:, None], scale=1 / rates.T).cdf(x))

    h = 1e-5
    shape_gradient = [
        (reference(shapes + h * d) - reference(shapes - h * d)) / (2 * h) for d in np.eye(2)
    ]
    np.testing.assert_allclose(gradients[1], shape_gradient, rtol=1e-7)


def test_truncated_gamma_cdf_shape_derivative():
    op = ir.CDF(ir.Truncated(ir.Gamma()))
    values = [0.7, 0.2, 1.7, 1.3, 2.3]

    def reference(a):
        dist = stats.gamma(a, scale=1 / 2.3)
        return (dist.cdf(0.7) - dist.cdf(0.2)) / (dist.cdf(1.7) - dist.cdf(0.2))

    expected = (reference(1.3 + 1e-5) - reference(1.3 - 1e-5)) / 2e-5
    np.testing.assert_allclose(evaluate(ir.VJP(op, 3), [1.0, *values]), expected, rtol=2e-7)


@pytest.mark.parametrize("op", [ir.Beta(), ir.Gamma()])
def test_cdf_parameter_gradients_over_shape_and_tail_grid(op):
    for a in [0.15, 1.0, 7.0, 120.0]:
        for b in [0.25, 1.0, 5.0, 90.0]:

            def distribution(a, b):
                return stats.beta(a, b) if isinstance(op, ir.Beta) else stats.gamma(a, scale=1 / b)

            for probability in [0.001, 0.5, 0.999]:
                x = distribution(a, b).ppf(probability)
                np.testing.assert_allclose(
                    evaluate(ir.CDF(op), [x, a, b]),
                    distribution(a, b).cdf(x),
                    rtol=1e-8,
                    atol=1e-11,
                )
                for argnum, parameter in [(1, a), (2, b)]:
                    h = 1e-5 * max(1.0, parameter)
                    plus, minus = [a, b], [a, b]
                    plus[argnum - 1] += h
                    minus[argnum - 1] -= h
                    expected = (distribution(*plus).cdf(x) - distribution(*minus).cdf(x)) / (2 * h)
                    actual = evaluate(ir.VJP(ir.CDF(op), argnum), [1.0, x, a, b])
                    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-9)


def test_student_cdf_parameter_gradients_over_tail_grid():
    for df in [0.3, 1.0, 2.7, 30.0, 120.0]:
        for probability in [0.001, 0.25, 0.5, 0.75, 0.999]:
            parameters = np.array([df, -0.7, 1.3])
            x = stats.t(*parameters).ppf(probability)
            for argnum, parameter in enumerate(parameters, 1):
                h = 1e-5 * max(1.0, abs(parameter))
                plus, minus = parameters.copy(), parameters.copy()
                plus[argnum - 1] += h
                minus[argnum - 1] -= h
                expected = (stats.t(*plus).cdf(x) - stats.t(*minus).cdf(x)) / (2 * h)
                actual = evaluate(ir.VJP(ir.CDF(ir.StudentT()), argnum), [1.0, x, *parameters])
                np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-9)


@pytest.mark.parametrize("op", [ir.Beta(), ir.Gamma()])
def test_higher_shape_derivatives_against_integrated_density_derivatives(op):
    x, a, b = 0.7, 2.3, 1.7
    beta = isinstance(op, ir.Beta)
    derivative = ir.CDF(op)
    values = [x, a, b]
    for order in range(1, 4):

        def integrand(t):
            # Complete Bell polynomials convert log-density derivatives to
            # density derivatives. This reference uses independent quadrature.
            log_derivatives = [
                np.log(t if beta else b * t)
                - special.digamma(a)
                + (special.digamma(a + b) if beta else 0.0)
            ]
            log_derivatives += [
                -special.polygamma(k - 1, a) + (special.polygamma(k - 1, a + b) if beta else 0.0)
                for k in range(2, order + 1)
            ]
            bell = [1.0]
            for n in range(1, order + 1):
                bell.append(
                    sum(
                        math.comb(n - 1, k - 1) * log_derivatives[k - 1] * bell[n - k]
                        for k in range(1, n + 1)
                    )
                )
            density = stats.beta.pdf(t, a, b) if beta else stats.gamma.pdf(t, a, scale=1 / b)
            return density * bell[order]

        expected = integrate.quad(integrand, 0, x, epsabs=1e-12, epsrel=1e-11)[0]
        derivative = ir.VJP(derivative, order)
        values = [1.0, *values]
        np.testing.assert_allclose(evaluate(derivative, values), expected, rtol=2e-8, atol=2e-10)


def test_beta_binomial_cdf_values_and_shape_gradients_for_large_counts():
    for n in [0, 1, 37, 1000]:
        for a, b in [(0.15, 90.0), (90.0, 0.15), (120.0, 120.0)]:
            dist = stats.betabinom(n, a, b)
            for probability in [0.001, 0.5, 0.999]:
                x = dist.ppf(probability)
                actual = evaluate(ir.CDF(ir.BetaBinomial()), [x, n, a, b])
                np.testing.assert_allclose(actual, dist.cdf(x), rtol=2e-9, atol=2e-11)
                for argnum, parameter in [(2, a), (3, b)]:
                    h = 1e-5 * max(1.0, parameter)
                    plus, minus = [a, b], [a, b]
                    plus[argnum - 2] += h
                    minus[argnum - 2] -= h
                    expected = (
                        stats.betabinom(n, *plus).cdf(x) - stats.betabinom(n, *minus).cdf(x)
                    ) / (2 * h)
                    actual = evaluate(ir.VJP(ir.CDF(ir.BetaBinomial()), argnum), [1.0, x, n, a, b])
                    np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=1e-8)


def test_non_scalar_bijector_cdf_is_not_mistaken_for_a_scalar_cdf():
    bijector = ir.Bijector(
        ir.VMap(ir.Exp(), (0,), 2),
        ir.VMap(ir.Log(), (0,), 2),
        ir.Composite(2, [ir.Sum(0)], [[0]]),
        sign=ir.Constant(1),
    )
    op = ir.CDF(ir.Bijected(ir.VMap(ir.Normal(), (0, None), 2), bijector))
    with pytest.raises(NotImplementedError, match="scalar bijected"):
        evaluate(op, [[1.0, 2.0], [0.0, 0.0], 1.0])


def test_beta_cdf_scan_parameter_gradients_and_second_derivative():
    op = ir.Composite(
        3,
        [ir.Scan(ir.CDF(ir.Beta()), 5, (None, None)), ir.Sum(0)],
        [[0, 1, 2], [3]],
    )
    values = np.array([0.4, 1.3, 0.7])
    inputs = [ir.RV(ir.Constant(v)) for v in values]
    output = ir.RV(op, *inputs)

    def reference(values):
        x, a, b = values
        total = 0.0
        for _ in range(5):
            x = stats.beta(a, b).cdf(x)
            total += x
        return total

    actual, gradients = rust.value_and_grad(output, inputs, list(values))
    h = 1e-5
    expected = [
        (reference(values + h * d) - reference(values - h * d)) / (2 * h) for d in np.eye(3)
    ]
    np.testing.assert_allclose(actual, reference(values), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(gradients), expected, rtol=2e-7)
    second = ir.VJP(ir.VJP(op, 1), 2)
    h = 1e-4
    direction = np.array([0.0, h, 0.0])
    expected_second = (
        reference(values + direction) - 2 * reference(values) + reference(values - direction)
    ) / h**2
    np.testing.assert_allclose(
        evaluate(second, [1.0, 1.0, *values]), expected_second, rtol=2e-6, atol=2e-7
    )
