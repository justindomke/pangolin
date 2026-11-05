"""Reverse derivatives, program reuse, and runtime validation for container Ops."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("_pangolin_rust")
from pangolin import ir, interface as pi, jax_backend
from pangolin.experimental import rust_backend as rust
from pangolin.experimental._rust_lowering import Builder
from pangolin.testing.backends.truncated_tests import exp_bijector


def compare(variables, values):
    evaluate = rust.ancestor_value_and_grad(variables)
    actual, gradients = evaluate(values)
    with jax.enable_x64(True):
        expected, expected_g = jax.value_and_grad(jax_backend.ancestor_log_prob(variables))(
            [jnp.asarray(v, dtype=float) for v in values]
        )
    np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=3e-8)
    assert isinstance(gradients, list)
    assert isinstance(expected_g, list)
    density = rust.ancestor_log_prob(variables)
    for k, (value, gradient, expected_gradient) in enumerate(
        zip(values, gradients, expected_g, strict=True)
    ):
        np.testing.assert_allclose(
            np.asarray(gradient), np.asarray(expected_gradient), atol=3e-7, rtol=3e-7
        )
        # Check every supplied coordinate, including bound/parameter parents.
        for index in np.ndindex(np.shape(value)):
            plus, minus = [np.array(v, dtype=float) for v in values], [
                np.array(v, dtype=float) for v in values
            ]
            plus[k][index] += 1e-5
            minus[k][index] -= 1e-5
            difference = (density(plus) - density(minus)) / 2e-5
            np.testing.assert_allclose(
                np.asarray(gradient)[index], difference, atol=3e-6, rtol=3e-6
            )
    # Reusing mutable native workspaces must not retain stale values or adjoints.
    again, again_g = evaluate(values)
    assert isinstance(again_g, list)
    assert actual == again
    for a, b in zip(gradients, again_g, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("axes", [(0, None), (None, 0), (0, 0), (None, None)])
def test_vmap_density_derivatives(axes):
    parents = [
        pi.normal(0, 1) if axis is None else pi.multi_normal(np.zeros(3), np.eye(3))
        for axis in axes
    ]
    values = [
        0.3 if axes[0] is None else np.array([0.3, -0.2, 0.7]),
        0.8 if axes[1] is None else np.array([0.7, 1.1, 0.6]),
    ]
    y = ir.RV(ir.VMap(ir.Normal(), axes, 3), *parents)
    compare([*parents, y], [*values, np.array([0.5, -0.1, 0.3])])


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_vmap_nonleading_deterministic_derivatives(axis):
    matrix = pi.normal(np.zeros((2, 2)), 1)
    vector = pi.multi_normal(np.zeros(2), np.eye(2))
    mapped = ir.RV(ir.VMap(ir.Matmul(), (axis, None)), matrix, vector)
    y = pi.multi_normal(mapped, np.eye(2))
    compare(
        [matrix, vector, y],
        [np.array([[1.3, 0.2], [0.2, 0.8]]), np.array([0.3, -0.2]), np.array([0.7, 0.1])],
    )


@pytest.mark.parametrize("map_outside", [False, True])
def test_scan_vmap_density_derivatives(map_outside):
    start = pi.multi_normal(np.zeros(2), np.eye(2))
    scale = pi.normal(0, 1)
    if map_outside:
        op = ir.VMap(ir.Scan(ir.Normal(), 3, (None,)), (0, None))
        value = np.array([[0.3, -0.2, 0.7], [-0.1, 0.4, 0.2]])
    else:
        op = ir.Scan(ir.VMap(ir.Normal(), (0, None)), 3, (None,))
        value = np.array([[0.3, -0.1], [-0.2, 0.4], [0.7, 0.2]])
    y = ir.RV(op, start, scale)
    compare([start, scale, y], [np.array([0.1, -0.4]), 0.8, value])


def test_deterministic_scan_reverse_accumulates_carry_and_shared_parent():
    start, multiplier = pi.normal(0, 1), pi.normal(0, 1)
    increments = pi.multi_normal(np.zeros(4), np.eye(4))
    step = ir.Composite(3, [ir.Mul(), ir.Add()], [[0, 1], [3, 2]])
    path = ir.RV(ir.Scan(step, 4, (None, 0)), start, multiplier, increments)
    y = pi.multi_normal(path, np.eye(4))
    compare(
        [start, multiplier, increments, y],
        [0.3, 0.7, np.array([0.2, -0.3, 0.1, 0.4]), np.array([0.5, 0.2, -0.1, 0.7])],
    )


def test_nested_scan_density_derivatives():
    start = pi.multi_normal(np.zeros(3), np.eye(3))
    scale = pi.normal(0, 1)
    inner = ir.Scan(ir.Normal(), 3, (None,))
    step = ir.Composite(3, [ir.Index(), inner], [[0, 1], [3, 2]])
    y = ir.RV(ir.Scan(step, 2, (None, None)), start, pi.constant(0), scale)
    compare(
        [start, scale, y],
        [np.array([0.3, -0.1, 0.4]), 0.8, np.array([[0.1, 0.4, -0.2], [0.5, 0.2, 0.7]])],
    )


@pytest.mark.parametrize("family", ["normal", "uniform", "exponential"])
@pytest.mark.parametrize(
    "lower,upper", [(False, False), (True, False), (False, True), (True, True)]
)
def test_truncated_density_derivatives(family, lower, upper):
    if family == "normal":
        op, values, lo, hi = ir.Normal(), [0.3, 0.8], -0.5, 1.4
    elif family == "uniform":
        op, values, lo, hi = ir.Uniform(), [-2.0, 3.0], -0.5, 1.4
    else:
        op, values, lo, hi = ir.Exponential(), [1.3], 0.2, 1.7
    values = ([lo] if lower else []) + ([hi] if upper else []) + values
    parents = [pi.normal(0, 1) for _ in values]
    y = ir.RV(ir.Truncated(op, lower=lower, upper=upper), *parents)
    compare([*parents, y], [*values, 0.6])


@pytest.mark.parametrize("wrapper", [ir.CDF, ir.Quantile, ir.LogProb])
@pytest.mark.parametrize("decreasing", [False, True])
def test_truncated_bijected_function_derivatives(wrapper, decreasing):
    values = [-3.0, -0.4, 0.3, 0.8] if decreasing else [0.4, 3.0, 0.3, 0.8]
    parents = [pi.normal(0, 1) for _ in values]
    query = pi.normal(0, 1)
    base = ir.Bijected(ir.Normal(), exp_bijector(decreasing))
    derived = ir.RV(wrapper(ir.Truncated(base)), query, *parents)
    y = pi.normal(derived, 0.7)
    query_value = 0.6 if wrapper is ir.Quantile else (-1.2 if decreasing else 1.2)
    compare([*parents, query, y], [*values, query_value, 0.4])


def test_nested_truncation_derivatives_cancel_inner_bounds():
    values = [-0.3, 0.8, -1.0, 2.0, 0.3, 0.8]
    parents = [pi.normal(0, 1) for _ in values]
    y = ir.RV(ir.Truncated(ir.Truncated(ir.Normal())), *parents)
    compare([*parents, y], [*values, 0.5])


def test_scan_truncated_derivatives():
    step = ir.Composite(4, [ir.Truncated(ir.Normal())], [[1, 2, 0, 3]])
    values = [0.3, -1.0, 2.0, 0.8]
    parents = [pi.normal(0, 1) for _ in values]
    y = ir.RV(ir.Scan(step, 3, (None, None, None)), *parents)
    compare([*parents, y], [*values, np.array([0.4, -0.1, 0.7])])


def test_invalid_truncation_recovery():
    lower, upper = pi.normal(0, 1), pi.normal(0, 1)
    y = ir.RV(ir.Truncated(ir.Uniform()), lower, upper, pi.constant(0), pi.constant(1))
    evaluate = rust.ancestor_value_and_grad([lower, upper, y])
    value, gradient = evaluate([0.2, 0.8, 0.5])
    for bounds in [(0, 0.8), (0.2, 1), (0.8, 0.2)]:
        with pytest.raises(ValueError):
            evaluate([*bounds, 0.5])
        again, again_g = evaluate([0.2, 0.8, 0.5])
        assert again == value
        np.testing.assert_array_equal(again_g, gradient)


@pytest.mark.parametrize("scan", [False, True])
def test_loop_program_size_does_not_grow_with_length(scan):
    sizes = []
    for length in [2, 1000]:
        builder = Builder()
        if scan:
            start = builder.eval(ir.Constant(0.3), [])
            scale = builder.eval(ir.Constant(0.8), [])
            result = builder.eval(ir.Scan(ir.Normal(), length, (None,)), [start, scale])
        else:
            mean = builder.eval(ir.Constant(0.3), [])
            scale = builder.eval(ir.Constant(0.8), [])
            result = builder.eval(ir.VMap(ir.Normal(), (None, None), length), [mean, scale])
        assert builder.shapes[result] == (length,)
        sizes.append((len(builder.records), len(builder.programs)))
    assert sizes == [(3, 1), (3, 1)]


@pytest.mark.parametrize("wrapper", [ir.CDF, ir.Quantile])
@pytest.mark.parametrize("family", ["normal", "uniform", "exponential"])
def test_truncated_scalar_function_derivatives(wrapper, family):
    if family == "normal":
        op, values = ir.Normal(), [-0.5, 1.4, 0.3, 0.8]
    elif family == "uniform":
        op, values = ir.Uniform(), [-0.5, 1.4, -2.0, 3.0]
    else:
        op, values = ir.Exponential(), [0.2, 1.7, 1.3]
    parents = [pi.normal(0, 1) for _ in values]
    query = pi.normal(0, 1)
    derived = ir.RV(wrapper(ir.Truncated(op)), query, *parents)
    y = pi.normal(derived, 0.7)
    compare([*parents, query, y], [*values, 0.6, 0.4])


@pytest.mark.parametrize("scan", [False, True])
def test_multivariate_loop_density_derivatives(scan):
    start = pi.multi_normal(np.zeros(2), np.eye(2))
    scales = pi.multi_normal(np.zeros(2), np.eye(2))
    squared = ir.RV(ir.VMap(ir.Mul(), (0, 0)), scales, scales)
    covariance = ir.RV(ir.DiagMatrix(), squared)
    op = (
        ir.Scan(ir.MultiNormal(), 3, (None,))
        if scan
        else ir.VMap(ir.MultiNormal(), (None, None), 3)
    )
    y = ir.RV(op, start, covariance)
    compare(
        [start, scales, y],
        [
            np.array([0.3, -0.2]),
            np.array([0.8, 1.1]),
            np.array([[0.1, 0.4], [0.5, -0.1], [0.7, 0.2]]),
        ],
    )
