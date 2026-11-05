"""Repeated executions must overwrite workspaces, including after failed calls."""

import numpy as np
import pytest

pytest.importorskip("_pangolin_rust")

from pangolin import ir
from pangolin.experimental import rust_backend
from pangolin.experimental._rust_lowering import prepare_expression


def test_identity_preserves_nonfinite_value_check():
    parents = [ir.RV(ir.Constant(v)) for v in [0.0, 0.0, 1.0]]
    endpoint = ir.RV(ir.Quantile(ir.Normal()), *parents)
    output = ir.RV(ir.Identity(), endpoint)
    with pytest.raises(ValueError, match="Non-finite deterministic"):
        rust_backend.ancestor_sample_flat([output])


def test_cached_index_gradient_clears_previous_scatter():
    x = ir.RV(ir.Constant(np.zeros(3)))
    index = ir.RV(ir.Constant(0))
    selected = ir.RV(ir.Index(), x, index)
    square = ir.RV(ir.Mul(), selected, selected)
    plan = prepare_expression(square, [x, index])
    for i in [0, 2, 1, 0]:
        values = np.array([0.3, -0.7, 1.2]) + i
        value, gradients = plan.output_value_and_grad([values.tolist(), [i]])
        expected = np.zeros(3)
        expected[i] = 2 * values[i]
        np.testing.assert_allclose(value, values[i] ** 2)
        np.testing.assert_allclose(gradients[0], expected)
        np.testing.assert_array_equal(gradients[1], [0])
    with pytest.raises(ValueError, match="Index"):
        plan.output_value_and_grad([[1, 2, 3], [5]])
    value, gradients = plan.output_value_and_grad([[1, 2, 3], [2]])
    np.testing.assert_allclose(value, 9)
    np.testing.assert_array_equal(gradients[0], [0, 0, 6])
    np.testing.assert_array_equal(gradients[1], [0])


def test_cached_scan_updates_shared_inputs_and_carry():
    start = ir.RV(ir.Constant(np.zeros(3)))
    rate = ir.RV(ir.Constant(np.ones(3)))
    body = ir.VMap(ir.Mul(), (0, 0), 3)
    path = ir.RV(ir.Scan(body, 7, (None,)), start, rate)
    total = ir.RV(ir.Sum(0), ir.RV(ir.Sum(0), path))
    plan = prepare_expression(total, [start, rate])
    for s, r in [(0.3, 0.8), (1.2, 0.5), (-0.7, 0.9)]:
        x, a = np.arange(3) + s, np.full(3, r)
        value, gradients = plan.output_value_and_grad([x.tolist(), a.tolist()])
        powers = np.arange(1, 8)
        expected_start = np.full(3, np.sum(r**powers))
        expected_rate = x * np.sum(powers * r ** (powers - 1))
        np.testing.assert_allclose(value, np.sum(x) * np.sum(r**powers))
        np.testing.assert_allclose(gradients, [expected_start, expected_rate])


@pytest.mark.parametrize("op", [ir.MultiNormal(), ir.Wishart()])
@pytest.mark.parametrize(
    "covariance",
    [
        np.array([[1, 2], [2, 1]]),
        np.ones((2, 2)),
        np.array([[1, 0.5], [0, 1]]),
        np.array([[np.nan, 0], [0, 1]]),
    ],
)
def test_matrix_parameters_checked_in_sampling_and_density(op, covariance):
    first = np.zeros(2) if isinstance(op, ir.MultiNormal) else 4.0
    parents = [ir.RV(ir.Constant(value)) for value in [first, covariance]]
    rv = ir.RV(op, *parents)
    with pytest.raises(ValueError):
        rust_backend.ancestor_sample_flat([rv], key=17)
    # For Wishart the evaluation value is also outside the support. Invalid
    # parameters must still raise, rather than being hidden by a -inf density.
    value = np.zeros(rv.shape)
    with pytest.raises(ValueError):
        rust_backend.ancestor_log_prob(rv)(value)
