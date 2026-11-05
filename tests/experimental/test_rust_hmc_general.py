"""General evaluator HMC against analytical Gaussian and conjugate posteriors."""

import numpy as np
import pytest
from scipy import stats
from typing import Any, cast

pytest.importorskip("_pangolin_rust")
from pangolin import ir, interface as pi
from pangolin.experimental import rust_backend as rust
from pangolin.experimental._rust_lowering import prepare
from pangolin.testing.backends.truncated_tests import exp_bijector


def constant(value):
    return ir.RV(ir.Constant(value))


def test_vector_normal_posterior():
    covariance = np.array([[1.0, 0.6], [0.6, 1.7]])
    noise = np.array([0.7, 0.9])
    observed = np.array([1.2, -0.7])
    x = pi.multi_normal(np.zeros(2), covariance)
    y = pi.normal(x, noise)
    draws, info = rust.sample_hmc(
        x, np.zeros(2), y, observed, num_samples=20000, step_size=0.18, seed=31
    )
    assert isinstance(draws, np.ndarray)
    posterior = np.linalg.inv(np.linalg.inv(covariance) + np.diag(1 / noise**2))
    mean = posterior @ (observed / noise**2)
    assert draws.shape == (20000, 2)
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.025)
    np.testing.assert_allclose(np.cov(draws.T), posterior, atol=0.025)
    assert info["accepted"].mean() > 0.95
    np.testing.assert_array_equal(info["num_gradient_evaluations"], info["num_integration_steps"])
    np.testing.assert_array_equal(observed, [1.2, -0.7])


def test_mixed_scalar_vector_pytree_and_zero_draw_shapes():
    offset = pi.normal(0, 1)
    x = pi.multi_normal(offset + np.zeros(2), np.eye(2))
    y = pi.normal(x, 0.7)
    variables = {"offset": offset, "vector": [x], "empty": ()}
    initial = {"offset": 0.0, "vector": [np.zeros(2)], "empty": ()}
    observed = np.array([1.1, -0.3])
    draws, _ = rust.sample_hmc(
        variables, initial, y, observed, num_samples=20000, step_size=0.16, seed=37
    )
    draws = cast(dict[str, Any], draws)
    actual = np.column_stack([draws["offset"], draws["vector"][0]])
    prior = np.array([[1, 1, 1], [1, 2, 1], [1, 1, 2]], dtype=float)
    cross = prior[:, 1:]
    innovation = prior[1:, 1:] + 0.49 * np.eye(2)
    mean = cross @ np.linalg.solve(innovation, [1.1, -0.3])
    covariance = prior - cross @ np.linalg.solve(innovation, cross.T)
    np.testing.assert_allclose(actual.mean(axis=0), mean, atol=0.025)
    np.testing.assert_allclose(np.cov(actual.T), covariance, atol=0.03)
    assert draws["empty"] == ()
    empty, info = rust.sample_hmc(variables, initial, y, observed, num_samples=0)
    empty = cast(dict[str, Any], empty)
    assert empty["offset"].shape == (0,)
    assert empty["vector"][0].shape == (0, 2)
    assert all(a.shape == (0,) for a in info.values())
    repeated, _ = rust.sample_hmc(
        variables, initial, y, observed, num_samples=30, step_size=0.16, seed=37
    )
    repeated = cast(dict[str, Any], repeated)
    np.testing.assert_array_equal(repeated["offset"], draws["offset"][:30])
    np.testing.assert_array_equal(repeated["vector"][0], draws["vector"][0][:30])


def test_gamma_poisson_observation():
    rate = pi.gamma(2.0, 1.3)
    y = pi.poisson(rate)
    draws, info = rust.sample_hmc(rate, 2.0, y, 3, num_samples=60000, step_size=0.13, seed=41)
    assert isinstance(draws, np.ndarray)
    assert np.all(draws > 0)
    np.testing.assert_allclose(draws.mean(), 5 / 2.3, atol=0.035)
    np.testing.assert_allclose(draws.var(), 5 / 2.3**2, atol=0.05)
    assert info["accepted"].mean() > 0.95


def test_beta_bernoulli_array_observations():
    probability = pi.beta(2.5, 3.5)
    y = ir.RV(ir.VMap(ir.Bernoulli(), (None,), 5), probability)
    observed = np.array([1, 0, 1, 1, 0])
    draws, _ = rust.sample_hmc(
        probability, 0.5, y, observed, num_samples=20000, step_size=0.025, seed=43
    )
    assert isinstance(draws, np.ndarray)
    assert np.all((draws > 0) & (draws < 1))
    np.testing.assert_allclose(draws.mean(), 0.5, atol=0.008)
    np.testing.assert_allclose(draws.var(), 1 / 48, atol=0.002)


def test_random_walk_latent_array():
    length = 3
    x = ir.RV(ir.Scan(ir.Normal(), length, (None,)), constant(0.0), constant(0.6))
    y = ir.RV(ir.VMap(ir.Normal(), (0, None), length), x, constant(0.4))
    observed = np.array([0.8, -0.1, 0.4])
    draws, _ = rust.sample_hmc(
        x, np.zeros(length), y, observed, num_samples=15000, step_size=0.11, seed=47
    )
    assert isinstance(draws, np.ndarray)
    prior = 0.36 * (np.minimum.outer(np.arange(length), np.arange(length)) + 1)
    covariance = np.linalg.inv(np.linalg.inv(prior) + np.eye(length) / 0.16)
    mean = covariance @ observed / 0.16
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.025)
    np.testing.assert_allclose(np.cov(draws.T), covariance, atol=0.015)


def test_truncated_normal_posterior_and_rejections():
    x = ir.RV(ir.Truncated(ir.Normal()), *map(constant, [-0.6, 1.1, 0.0, 1.0]))
    y = pi.normal(x, 0.8)
    draws, info = rust.sample_hmc(x, 0.0, y, 0.4, num_samples=20000, step_size=0.045, seed=53)
    assert isinstance(draws, np.ndarray)
    mean, std = 0.4 / 1.64, np.sqrt(0.64 / 1.64)
    reference = stats.truncnorm((-0.6 - mean) / std, (1.1 - mean) / std, loc=mean, scale=std)
    assert np.all((draws > -0.6) & (draws < 1.1))
    np.testing.assert_allclose(draws.mean(), reference.mean(), atol=0.02)
    np.testing.assert_allclose(draws.var(), reference.var(), atol=0.015)
    assert (~info["accepted"]).any()
    previous = np.r_[0.0, draws[:-1]]
    np.testing.assert_array_equal(draws[~info["accepted"]], previous[~info["accepted"]])


def test_bijected_latent_log_posterior():
    x = ir.RV(ir.Bijected(ir.Normal(), exp_bijector()), constant(0.0), constant(0.5))
    y = pi.normal(pi.log(x), 0.7)
    draws, _ = rust.sample_hmc(x, 1.0, y, 0.3, num_samples=15000, step_size=0.1, seed=59)
    assert isinstance(draws, np.ndarray)
    log_draws = np.log(draws)
    np.testing.assert_allclose(log_draws.mean(), 0.3 * 0.25 / 0.74, atol=0.02)
    np.testing.assert_allclose(log_draws.var(), 0.25 * 0.49 / 0.74, atol=0.015)


def test_hmc_target_contains_a_vjp():
    x = pi.normal(0, 1)
    score = ir.RV(
        ir.VJP(ir.LogProb(ir.Normal()), 0), constant(1.0), x, constant(0.0), constant(1.0)
    )
    y = pi.normal(score, 0.7)
    draws, _ = rust.sample_hmc(x, 0.0, y, 0.8, num_samples=15000, step_size=0.18, seed=61)
    assert isinstance(draws, np.ndarray)
    np.testing.assert_allclose(draws.mean(), -0.8 / 1.49, atol=0.025)
    np.testing.assert_allclose(draws.var(), 0.49 / 1.49, atol=0.02)


def test_observations_are_constants_not_differentiation_inputs():
    rate = pi.gamma(2, 1)
    y = pi.poisson(rate)
    plan, _, _ = prepare([rate, y], fixed={y: [3.0]})
    actual, gradient = plan.value_and_grad([[2.0]])
    expected = stats.gamma.logpdf(2.0, 2) + stats.poisson.logpmf(3, 2.0)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(gradient, [[4 / 2.0 - 2]])
    with pytest.raises(ValueError, match="continuous latent"):
        rust.sample_hmc(y, 0, rate, 2.0)
    with pytest.raises(ValueError, match="random"):
        rust.sample_hmc(pi.constant(1.0), 1.0)
    with pytest.raises(ValueError, match="shape"):
        rust.sample_hmc(rate, 2.0, y, np.array([3, 4]))
