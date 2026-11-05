"""Explicit higher-order derivatives, separate from native gradient conformance."""

import numpy as np
import pytest

pytest.importorskip("_pangolin_rust")

from pangolin.experimental import rust_backend
from pangolin.experimental._rust_lowering import prepare_expression
from pangolin import ir
from pangolin.testing.backends import VJPTests


class TestRustVJP(VJPTests):
    ancestor_sample_flat = staticmethod(rust_backend.ancestor_sample_flat)
    cast = staticmethod(np.asarray)


def test_native_gradient_of_score_and_cached_input_values():
    x, location, scale, weight = [ir.RV(ir.Constant(v)) for v in [0.4, -0.3, 1.2, 1.3]]
    score = ir.RV(ir.VJP(ir.LogProb(ir.Normal()), 0), weight, x, location, scale)
    plan = prepare_expression(score, [x, scale])
    for value, std in [(0.4, 1.2), (-0.7, 0.8), (1.1, 1.7)]:
        actual, gradient = plan.output_value_and_grad([[value], [std]])
        np.testing.assert_allclose(actual, -1.3 * (value + 0.3) / std**2)
        np.testing.assert_allclose(gradient, [[-1.3 / std**2], [2 * 1.3 * (value + 0.3) / std**3]])
    with pytest.raises(ValueError, match="parameters"):
        plan.output_value_and_grad([[0.4], [-1.2]])
    actual, gradient = plan.output_value_and_grad([[0.7], [1.4]])
    np.testing.assert_allclose(actual, -1.3 / 1.4**2)
    np.testing.assert_allclose(gradient, [[-1.3 / 1.4**2], [2 * 1.3 / 1.4**3]])


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_truncated_vjp_checks_original_probability(probability):
    op = ir.VJP(ir.Quantile(ir.Truncated(ir.Normal())), 0)
    inputs = [ir.RV(ir.Constant(v)) for v in [1.0, probability, -1.0, 1.0, 0.0, 1.0]]
    with pytest.raises(ValueError, match="probability"):
        rust_backend.ancestor_sample_flat([ir.RV(op, *inputs)])


def test_unused_gradient_preserves_truncation_validation():
    base = ir.Composite(
        6, [ir.Quantile(ir.Truncated(ir.Normal())), ir.Constant(1.0)], [[0, 1, 2, 3, 4], []]
    )
    op = ir.VJP(base, 5)
    for probability in [0.3, -0.1]:
        inputs = [
            ir.RV(ir.Constant(v)) for v in [1.0, probability, -1.0, 1.0, 0.0, 1.0, np.ones((2, 3))]
        ]
        output = ir.RV(op, *inputs)
        if probability < 0:
            with pytest.raises(ValueError, match="probability"):
                rust_backend.ancestor_sample_flat([output])
        else:
            [gradient] = rust_backend.ancestor_sample_flat([output])
            np.testing.assert_array_equal(gradient, np.zeros((2, 3)))


def test_beta_cdf_shape_derivative():
    op = ir.VJP(ir.CDF(ir.Beta()), 1)
    inputs = [ir.RV(ir.Constant(v)) for v in [1.0, 0.4, 1.7, 1.0]]
    [gradient] = rust_backend.ancestor_sample_flat([ir.RV(op, *inputs)])
    np.testing.assert_allclose(gradient, 0.4**1.7 * np.log(0.4), rtol=1e-10)
