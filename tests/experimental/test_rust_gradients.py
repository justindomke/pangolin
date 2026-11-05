"""Derivative checks complementing the shared value/sampling conformance suite."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("_pangolin_rust")
from pangolin import ir, interface as pi, jax_backend
from pangolin.experimental import rust_backend as rust
from pangolin.experimental._rust_lowering import prepare, array_inputs


def prior(value):
    value = np.asarray(value)
    if value.ndim == 0:
        return pi.normal(0, 1)
    if value.ndim == 1:
        return pi.multi_normal(np.zeros(value.size), np.eye(value.size))
    return pi.wishart(value.shape[0] + 3, np.eye(value.shape[0]))


def compare(vars, values, active=None):
    # Native gradients include zero entries for discrete evaluation values.
    # The public gradient factory deliberately rejects discrete input RVs.
    evaluator, tree, leaves = prepare(vars)
    value, gradient = evaluator.value_and_grad(array_inputs(values, tree, leaves))
    gradients = [np.asarray(g).reshape(v.shape) for g, v in zip(gradient, leaves)]
    with jax.enable_x64(True):
        expected, expected_g = jax.value_and_grad(
            jax_backend.ancestor_log_prob(vars), allow_int=True
        )([jnp.asarray(v, dtype=int if rv.op.discrete else float) for v, rv in zip(values, vars)])
    np.testing.assert_allclose(value, expected, rtol=2e-9, atol=2e-9)
    if active is None:
        active = [i for i, rv in enumerate(vars) if not rv.op.discrete]
    for i in active:
        np.testing.assert_allclose(gradients[i], expected_g[i], rtol=2e-8, atol=2e-8)
    return gradients


scalar_cases = [
    (ir.Add(), [0.4, 0.7]),
    (ir.Sub(), [0.4, 0.7]),
    (ir.Mul(), [0.4, 0.7]),
    (ir.Div(), [0.4, 0.7]),
    (ir.Pow(), [1.4, 0.7]),
    (ir.Abs(), [-0.4]),
    (ir.Cos(), [0.4]),
    (ir.Sin(), [0.4]),
    (ir.Tan(), [0.4]),
    (ir.Arccos(), [0.4]),
    (ir.Arcsin(), [0.4]),
    (ir.Arctan(), [0.4]),
    (ir.Arccosh(), [1.4]),
    (ir.Arcsinh(), [0.4]),
    (ir.Arctanh(), [0.4]),
    (ir.Exp(), [0.4]),
    (ir.InvLogit(), [0.4]),
    (ir.Log(), [1.4]),
    (ir.Loggamma(), [2.4]),
    (ir.Logit(), [0.4]),
    (ir.Step(), [-0.4]),
    (ir.Identity(), [0.4]),
]


@pytest.mark.parametrize("op,values", scalar_cases)
def test_scalar_derivatives(op, values):
    inputs = [prior(v) for v in values]
    out = ir.RV(op, *inputs)
    y = pi.normal(out, 1.3)
    variables, point = [*inputs, y], [*values, 0.6]
    gradients = compare(variables, point)
    density = rust.ancestor_log_prob(variables)
    for i in range(len(point)):
        plus, minus = list(point), list(point)
        plus[i] += 1e-5
        minus[i] -= 1e-5
        assert gradients[i] == pytest.approx(
            (density(plus) - density(minus)) / 2e-5, rel=2e-7, abs=2e-8
        )


A = np.array([[2.0, 0.3], [0.3, 1.4]])
B = np.array([[1.3, -0.1], [-0.1, 1.7]])
v = np.array([0.4, -0.2])


@pytest.mark.parametrize(
    "op,values",
    [
        (ir.Matmul(), [v, v]),
        (ir.Matmul(), [A, v]),
        (ir.Matmul(), [v, A]),
        (ir.Matmul(), [A, B]),
        (ir.Inv(), [A]),
        (ir.Cholesky(), [A]),
        (ir.Transpose(), [A]),
        (ir.Diag(), [A]),
        (ir.DiagMatrix(), [v]),
        (ir.Identity(), [A]),
    ],
)
def test_array_derivatives(op, values):
    inputs = [prior(a) for a in values]
    out = ir.RV(op, *inputs)
    if out.ndim == 2:
        out = pi.matmul(pi.constant([0.7, 1.2]), out)
    if out.ndim == 1:
        out = pi.matmul(out, pi.constant([0.3, -0.8]))
    y = pi.normal(out, 1.3)
    variables, point = [*inputs, y], [*values, 0.6]
    gradients = compare(variables, point)
    # Symmetric perturbations remain inside the matrix-valued prior's support.
    density = rust.ancestor_log_prob(variables)
    for i, a in enumerate(values):
        direction = np.array([[0.2, 0.3], [0.3, -0.1]]) if a.ndim == 2 else np.array([0.2, -0.3])
        plus, minus = list(point), list(point)
        plus[i], minus[i] = a + 1e-5 * direction, a - 1e-5 * direction
        actual = np.sum(gradients[i] * direction)
        assert actual == pytest.approx((density(plus) - density(minus)) / 2e-5, rel=2e-7, abs=2e-8)


cases = [
    (ir.Normal(), [0.3, 1.2], 0.7, []),
    (ir.NormalPrec(), [0.3, 1.2], 0.7, []),
    (ir.Lognormal(), [0.3, 1.2], 0.7, []),
    (ir.Cauchy(), [0.3, 1.2], 0.7, []),
    (ir.Bernoulli(), [0.37], 1.0, []),
    (ir.BernoulliLogit(), [0.2], 0.0, []),
    (ir.Beta(), [2.3, 1.7], 0.4, []),
    (ir.Binomial(), [7.0, 0.35], 3.0, [0]),
    (ir.Categorical(), [np.array([0.2, 0.3, 0.5])], 2.0, []),
    (ir.Uniform(), [-0.4, 1.7], 0.2, []),
    (ir.BetaBinomial(), [8.0, 1.2, 2.1], 3.0, [0]),
    (ir.Exponential(), [1.2], 0.7, []),
    (ir.Gamma(), [2.3, 1.2], 0.7, []),
    (ir.Poisson(), [2.3], 2.0, []),
    (ir.StudentT(), [3.2, 0.3, 1.2], 0.7, []),
    (ir.Dirichlet(), [np.array([1.2, 2.3, 1.7])], np.array([0.2, 0.3, 0.5]), []),
    (ir.Multinomial(), [7.0, np.array([0.2, 0.3, 0.5])], np.array([1.0, 2.0, 4.0]), [0]),
    (ir.MultiNormal(), [v, A], np.array([0.3, 0.7]), []),
    (ir.Wishart(), [4.3, A], B, []),
]


@pytest.mark.parametrize("op,parameters,value,fixed", cases)
def test_primitive_density_derivatives(op, parameters, value, fixed):
    parents = [pi.constant(p) if i in fixed else prior(p) for i, p in enumerate(parameters)]
    y = ir.RV(op, *parents)
    variables = [p for i, p in enumerate(parents) if i not in fixed] + [y]
    values = [p for i, p in enumerate(parameters) if i not in fixed] + [value]
    compare(variables, values)


@pytest.mark.parametrize(
    "transform,base,params,value",
    [
        (pi.tforms.exp, pi.normal, [0.3, 1.2], 0.7),
        (pi.tforms.log, pi.exponential, [1.2], 0.7),
        (pi.tforms.logit, pi.uniform, [0.0, 1.0], 0.7),
        (pi.tforms.inv_logit, pi.normal, [0.3, 1.2], 0.7),
        (pi.tforms.cholesky, pi.wishart, [4.3, A], np.linalg.cholesky(B)),
    ],
)
def test_bijection_density_derivatives(transform, base, params, value):
    # Fixed Uniform endpoints are the domain required by the logit transform.
    parents = [pi.constant(p) if base is pi.uniform else prior(p) for p in params]
    y = transform(base)(*parents)
    variables = [p for p in parents if p.op.random] + [y]
    values = ([] if base is pi.uniform else params) + [value]
    compare(variables, values)
    # Independent derivative of the transformed observation's density.
    evaluate = rust.ancestor_value_and_grad(variables)
    density = rust.ancestor_log_prob(variables)
    _, gradients = evaluate(values)
    direction = np.array([[0.2, 0.0], [-0.1, 0.3]]) if np.ndim(value) == 2 else 0.4
    plus, minus = list(values), list(values)
    plus[-1], minus[-1] = value + 1e-5 * direction, value - 1e-5 * direction
    np.testing.assert_allclose(
        np.sum(gradients[-1] * direction),
        (density(plus) - density(minus)) / 2e-5,
        rtol=2e-7,
        atol=2e-8,
    )
