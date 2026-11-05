"""Automatic Rust HMC against conjugate posteriors and exact forward sampling."""

import numpy as np
import pytest

pytest.importorskip("_pangolin_rust")
from pangolin import ir, interface as pi
from pangolin.experimental import rust_backend as rust
from pangolin.experimental._rust_lowering import prepare


def test_beta_bernoulli_automatic_unconstraining():
    p = pi.beta(2.5, 3.5)
    y = ir.RV(ir.VMap(ir.Bernoulli(), (None,), 5), p)
    draws = rust.sample_flat(
        [p], [y], [np.array([1, 0, 1, 1, 0])], num_samples=12000, step_size=0.25, seed=71
    )[0][1000:]
    assert np.all((draws > 0) & (draws < 1))
    np.testing.assert_allclose(draws.mean(), 0.5, atol=0.012)
    np.testing.assert_allclose(draws.var(), 1 / 48, atol=0.002)


def test_vector_gamma_poisson_posterior():
    shape, rate = np.array([2.0, 3.0, 4.0]), np.array([1.0, 1.5, 2.0])
    x = pi.gamma(shape, rate)
    y = pi.poisson(x)
    observed = np.array([1, 4, 7])
    draws = rust.sample_flat([x], [y], [observed], num_samples=15000, step_size=0.18, seed=73)[0][
        1000:
    ]
    assert draws.shape == (14000, 3)
    assert np.all(draws > 0)
    np.testing.assert_allclose(draws.mean(0), (shape + observed) / (rate + 1), atol=0.03)
    np.testing.assert_allclose(draws.var(0), (shape + observed) / (rate + 1) ** 2, atol=0.04)


def test_dirichlet_categorical_shape_changing_transform():
    alpha = np.array([2.0, 3.0, 4.0])
    p = pi.dirichlet(alpha)
    y = ir.RV(ir.VMap(ir.Categorical(), (None,), 4), p)
    values = np.array([0, 1, 1, 2])
    draws = rust.sample_flat([p], [y], [values], num_samples=15000, step_size=0.2, seed=79)[0][
        1000:
    ]
    posterior = alpha + np.bincount(values, minlength=3)
    total = posterior.sum()
    covariance = (np.diag(posterior * total) - np.outer(posterior, posterior)) / (
        total**2 * (total + 1)
    )
    assert draws.shape == (14000, 3)
    assert np.all(draws > 0)
    np.testing.assert_allclose(draws.sum(1), 1, atol=1e-14)
    np.testing.assert_allclose(draws.mean(0), posterior / total, atol=0.012)
    np.testing.assert_allclose(np.cov(draws.T), covariance, atol=0.0015)


def test_parent_dependent_uniform_bounds():
    a = pi.normal(0, 1)
    x = pi.uniform(a, a + 2)
    y = pi.normal(x, 0.7)
    draws = rust.sample_flat([a, x], [y], [0.5], num_samples=15000, step_size=0.15, seed=83)
    a_draws, x_draws = [d[1000:] for d in draws]
    assert np.all((x_draws > a_draws) & (x_draws < a_draws + 2))
    # Integrate out x to obtain the marginal density of the moving lower bound.
    from scipy.integrate import quad
    from scipy.stats import norm

    density = lambda a: norm.pdf(a) * (norm.cdf((a + 2 - 0.5) / 0.7) - norm.cdf((a - 0.5) / 0.7))
    normalizer = quad(density, -10, 10)[0]
    mean = quad(lambda a: a * density(a), -10, 10)[0] / normalizer
    np.testing.assert_allclose(a_draws.mean(), mean, atol=0.035)


def test_truncated_reconstruction():
    x = pi.truncated(pi.normal, 0, 2)(0, 1)
    y = pi.normal(x, 0.7)
    draws = rust.sample_flat([x], [y], [0.8], num_samples=12000, step_size=0.2, seed=89)[0][1000:]
    from scipy.stats import truncnorm

    mean, std = 0.8 / 1.49, np.sqrt(0.49 / 1.49)
    reference = truncnorm(-mean / std, (2 - mean) / std, loc=mean, scale=std)
    assert np.all((draws > 0) & (draws < 2))
    np.testing.assert_allclose(draws.mean(), reference.mean(), atol=0.025)
    np.testing.assert_allclose(draws.var(), reference.var(), atol=0.015)


def test_calculate_pytree_and_posterior_predictive_discrete():
    p = pi.beta(2, 3)
    y = pi.bernoulli(p)
    future = pi.bernoulli(p)
    result = rust.hmc.sample(
        {"p": p, "twice": 2 * p, "future": [future], "empty": ()},
        y,
        1,
        num_samples=15000,
        step_size=0.25,
        seed=97,
    )
    assert result["empty"] == ()
    np.testing.assert_array_equal(result["twice"], 2 * result["p"])
    assert result["future"][0].dtype == np.int64
    np.testing.assert_allclose(result["future"][0].mean(), 0.5, atol=0.02)
    mean = rust.hmc.E(p, y, 1, num_samples=15000, step_size=0.25, seed=97)
    np.testing.assert_allclose(mean, 0.5, atol=0.015)


def test_forward_sampling_shared_nodes_and_fixed_boundary():
    x = pi.normal(0, 1)
    y = pi.normal(x, 2)
    draws = rust.sample_flat([x, y, y, y - x], [x], [3.0], num_samples=15000, seed=101)
    np.testing.assert_array_equal(draws[0], np.full(15000, 3.0))
    np.testing.assert_array_equal(draws[1], draws[2])
    np.testing.assert_array_equal(draws[3], draws[1] - 3)
    np.testing.assert_allclose(draws[1].mean(), 3, atol=0.06)
    np.testing.assert_allclose(draws[1].var(), 4, atol=0.12)
    # The boundary cuts off this invalid prior; it is never evaluated.
    invalid = pi.normal(0, -1)
    child = pi.normal(invalid, 1)
    draws = rust.sample_flat([child], [invalid], [2.0], num_samples=100, seed=103)
    assert np.isfinite(draws[0]).all()


def test_no_observations_prior_and_forced_hmc():
    p = pi.beta(2, 3)
    y = pi.bernoulli(p)
    samples = rust.sample_flat([p, y], [], [], num_samples=20000, seed=107)
    np.testing.assert_allclose(samples[0].mean(), 0.4, atol=0.012)
    np.testing.assert_allclose(samples[1].mean(), 0.4, atol=0.012)
    hmc_samples = rust.sample_flat(
        [p], [], [], deferred=False, num_samples=12000, step_size=0.3, seed=109
    )
    np.testing.assert_allclose(hmc_samples[0].mean(), 0.4, atol=0.015)
    with pytest.raises(ValueError, match="continuous"):
        rust.sample_flat([y], [], [], deferred=False)


def test_empty_requests_zero_draws_and_reproducibility():
    x = pi.normal(0, 1)
    y = pi.normal(x, 1)
    assert rust.sample_flat([], [], [], num_samples=5) == []
    assert rust.sample_flat([x], [y], [1.0], num_samples=0)[0].shape == (0,)
    for deferred in [False, True]:
        first = rust.sample_flat([x, x], [], [], num_samples=20, deferred=deferred, seed=113)
        second = rust.sample_flat([x, x], [], [], num_samples=20, deferred=deferred, seed=113)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[0], first[1])


def test_conditional_native_sampler_array_inputs():
    x = pi.normal(np.zeros(2), 1)
    y = x * 2
    plan, _, _ = prepare([y], sampling=True, boundary=[x])
    values = [[[1.0, 2.0], [3.0, 4.0]]]
    np.testing.assert_array_equal(plan.sample_given(values, 0, 2), [[[2.0, 4.0], [6.0, 8.0]]])
    for invalid in [[], [[[1.0]]], [[[np.nan, 1.0], [2.0, 3.0]]]]:
        with pytest.raises(ValueError):
            plan.sample_given(invalid, 0, 2)


def test_inference_validation():
    x = pi.normal(0, 1)
    y = pi.normal(x, 1)
    for observed, values in [
        ([y], []),
        ([y, y], [1.0, 2.0]),
        ([x + 1], [1.0]),
        ([y], [np.ones(2)]),
        ([y], [np.nan]),
    ]:
        with pytest.raises(ValueError):
            rust.sample_flat([x], observed, values, num_samples=0)
    for options in [
        dict(num_samples=-1),
        dict(num_samples=True),
        dict(step_size=0),
        dict(step_size=np.inf),
        dict(seed=-1),
        dict(seed=True),
    ]:
        with pytest.raises(ValueError):
            rust.sample_flat([x], [], [], **options)
    with pytest.raises(ValueError, match="initialize"):
        rust.sample_flat([x], [pi.normal(x, -1)], [1.0], num_samples=1)


def test_wishart_covariance_shape_changing_transform():
    precision = pi.wishart(5.0, np.eye(2))
    y = pi.multi_normal(np.zeros(2), pi.inv(precision))
    observed = np.array([0.3, -0.2])
    draws = rust.sample_flat(
        [precision], [y], [observed], num_samples=20000, step_size=0.08, seed=127
    )[0][1000:]
    scale = np.linalg.inv(np.eye(2) + np.outer(observed, observed))
    assert draws.shape == (19000, 2, 2)
    np.testing.assert_allclose(draws, draws.swapaxes(1, 2), atol=1e-13)
    assert np.all(np.linalg.eigvalsh(draws) > 0)
    np.testing.assert_allclose(draws.mean(0), 6 * scale, atol=0.12)


def test_scanned_exponentials_automatic_transform():
    # Each positive state is the rate of the next exponential draw.
    x = ir.RV(ir.Scan(ir.Exponential(), 3, ()), pi.constant(1.0))
    y = pi.poisson(x)
    draws = rust.sample_flat(
        [x], [y], [np.array([1, 2, 1])], num_samples=20000, step_size=0.12, seed=131
    )[0][1000:]
    assert np.all(draws > 0)
    # Integrate first and last states analytically, then the middle state numerically.
    from scipy.integrate import quad

    density = lambda middle: middle**3 * np.exp(-middle) / ((2 + middle) ** 3 * (1 + middle) ** 2)
    mass = quad(density, 0, np.inf)[0]
    mean = [
        quad(lambda middle: f(middle) * density(middle), 0, np.inf)[0] / mass
        for f in [lambda v: 3 / (2 + v), lambda v: v, lambda v: 2 / (1 + v)]
    ]
    np.testing.assert_allclose(draws.mean(0), mean, atol=0.04)


def test_initialization_retries_invalid_prior_draw():
    scale = pi.normal(0, 1)
    y = pi.normal(0, scale)
    seed = 0
    initialization_seed = int(
        np.random.SeedSequence(seed).spawn(3)[0].generate_state(1, dtype=np.uint64)[0]
    )
    first = rust.ancestor_sample_flat([scale], key=initialization_seed)[0]
    assert first < 0  # Invalid scale for the observation's Normal distribution.
    draws = rust.sample_flat([scale], [y], [1.0], num_samples=100, seed=seed)[0]
    assert np.isfinite(draws).all()
    assert np.all(draws > 0)
