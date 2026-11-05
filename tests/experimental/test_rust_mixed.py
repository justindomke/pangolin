"""Mixed Rust transitions checked against enumeration and conjugate mixture posteriors."""

import itertools

import numpy as np
import pytest
from scipy import integrate, special, stats

pytest.importorskip("_pangolin_rust")
from pangolin import interface as pi, ir
from pangolin.experimental import rust_backend as rust, rust_mixed as mixed
from pangolin.experimental._rust_lowering import prepare
from pangolin.testing.inference.posterior_tests import check_moments, check_scalar


def probabilities(log_weights):
    return np.exp(log_weights - special.logsumexp(log_weights))


def check_discrete(samples, states, weights):
    flat = samples.reshape(len(samples), -1)
    empirical = np.all(flat[:, None, :] == states[None, :, :], axis=2).mean(0)
    np.testing.assert_allclose(empirical.sum(), 1)
    np.testing.assert_allclose(empirical, weights, atol=0.02, rtol=0)
    mean = weights @ states
    covariance = (states - mean).T @ (weights[:, None] * (states - mean))
    variable = np.diag(covariance) > 0
    if variable.any():
        check_moments(flat[:, variable], mean[variable], covariance[np.ix_(variable, variable)])
    assert np.issubdtype(samples.dtype, np.integer)


@pytest.mark.parametrize(
    "distribution,prior",
    [
        (lambda: pi.bernoulli(0.3), stats.bernoulli(0.3)),
        (lambda: pi.bernoulli_logit(-0.6), stats.bernoulli(special.expit(-0.6))),
        (lambda: pi.binomial(4, 0.35), stats.binom(4, 0.35)),
        (
            lambda: pi.categorical([0.2, 0.5, 0.3]),
            stats.rv_discrete(values=(np.arange(3), [0.2, 0.5, 0.3])),
        ),
    ],
)
def test_discrete_posterior(distribution, prior):
    z = distribution()
    y = pi.normal(z, 0.9)
    samples = mixed.hmc.sample(z, y, 1.1, num_samples=24000, seed=5)[1000:]
    states = np.arange(int(prior.support()[1]) + 1)
    weights = probabilities(prior.logpmf(states) + stats.norm.logpdf(1.1, states, 0.9))
    check_discrete(samples, states[:, None], weights)


def test_beta_bernoulli_gaussian_observation_and_prediction():
    p = pi.beta(2.0, 3.0)
    z = pi.bernoulli(p)
    y = pi.normal(z, 0.7)
    future = pi.bernoulli(p)
    samples = mixed.hmc.sample(
        {"p": p, "z": z, "future": future, "empty": ()},
        y,
        0.8,
        num_samples=30000,
        step_size=0.2,
        seed=7,
    )
    ps, zs, futures = [samples[k][1000:] for k in ["p", "z", "future"]]
    weight = probabilities(np.log([0.6, 0.4]) + stats.norm.logpdf(0.8, [0, 1], 0.7))[1]
    conditional_mean = np.array([2 / 6, 3 / 6])
    conditional_var = np.array([2 * 4, 3 * 3]) / (6**2 * 7)
    mean = (1 - weight) * conditional_mean[0] + weight * conditional_mean[1]
    variance = (
        (1 - weight) * conditional_var[0]
        + weight * conditional_var[1]
        + weight * (1 - weight) * (conditional_mean[1] - conditional_mean[0]) ** 2
    )
    covariance = weight * (1 - weight) / 6
    check_moments(
        np.column_stack([ps, zs]),
        np.array([mean, weight]),
        np.array([[variance, covariance], [covariance, weight * (1 - weight)]]),
    )
    for value in [0, 1]:
        check_scalar(ps[zs == value], stats.beta(2 + value, 4 - value))
    np.testing.assert_allclose(futures.mean(), mean, atol=0.025)
    np.testing.assert_allclose(np.mean(futures * zs), weight * 0.5, atol=0.025)
    assert samples["empty"] == ()
    assert zs.dtype == futures.dtype == np.int64


def test_categorical_gaussian_mixture():
    prior = np.array([0.25, 0.45, 0.3])
    locations = np.array([-1.0, 0.2, 1.1])
    z = pi.categorical(prior)
    x = pi.normal(pi.constant(locations)[z], 0.8)
    y = pi.normal(x, 0.7)
    xs, zs = mixed.hmc.sample([x, z], y, 0.6, num_samples=30000, step_size=0.2, seed=11)
    xs, zs = xs[1000:], zs[1000:]
    weights = probabilities(np.log(prior) + stats.norm.logpdf(0.6, locations, np.sqrt(1.13)))
    variance = 1 / (1 / 0.64 + 1 / 0.49)
    means = variance * (locations / 0.64 + 0.6 / 0.49)
    mean = weights @ means
    covariance = weights @ (np.arange(3) * means) - (weights @ np.arange(3)) * mean
    joint_cov = np.array(
        [
            [variance + weights @ (means - mean) ** 2, covariance],
            [covariance, weights @ (np.arange(3) - weights @ np.arange(3)) ** 2],
        ]
    )
    check_discrete(zs, np.arange(3)[:, None], weights)
    check_moments(np.column_stack([xs, zs]), np.array([mean, weights @ np.arange(3)]), joint_cov)
    for k in range(3):
        check_scalar(xs[zs == k], stats.norm(means[k], np.sqrt(variance)))


def test_dirichlet_categorical_latent_mixture():
    alpha = np.array([1.5, 2.0, 2.5])
    locations = np.array([-1.0, 0.2, 1.2])
    p = pi.dirichlet(alpha)
    z = pi.categorical(p)
    y = pi.normal(pi.constant(locations)[z], 0.8)
    ps, zs = mixed.hmc.sample([p, z], y, 0.5, num_samples=30000, step_size=0.15, seed=13)
    ps, zs = ps[1000:], zs[1000:]
    weights = probabilities(np.log(alpha / alpha.sum()) + stats.norm.logpdf(0.5, locations, 0.8))
    check_discrete(zs, np.arange(3)[:, None], weights)
    for k in range(3):
        posterior = alpha + np.eye(3)[k]
        total = posterior.sum()
        covariance = (np.diag(posterior * total) - np.outer(posterior, posterior)) / (
            total**2 * (total + 1)
        )
        check_moments(ps[zs == k], posterior / total, covariance)
    np.testing.assert_allclose(ps.mean(0), (alpha + weights) / (alpha.sum() + 1), atol=0.025)


def test_discrete_dependent_unconstraining_bounds():
    z = pi.bernoulli(0.35)
    lower = -0.5 + 0.7 * z
    width = 1 + 0.5 * z
    x = pi.uniform(lower, lower + width)
    y = pi.normal(x, 0.6)
    zs, xs = mixed.hmc.sample([z, x], y, 0.8, num_samples=30000, step_size=0.2, seed=17)
    zs, xs = zs[1000:], xs[1000:]
    lo, widths = np.array([-0.5, 0.2]), np.array([1.0, 1.5])
    hi = lo + widths
    mass = stats.norm.cdf((hi - 0.8) / 0.6) - stats.norm.cdf((lo - 0.8) / 0.6)
    weights = probabilities(np.log([0.65, 0.35]) + np.log(mass / widths))
    check_discrete(zs, np.arange(2)[:, None], weights)
    assert np.all((xs > lo[zs]) & (xs < hi[zs]))
    for k in range(2):
        check_scalar(
            xs[zs == k],
            stats.truncnorm((lo[k] - 0.8) / 0.6, (hi[k] - 0.8) / 0.6, loc=0.8, scale=0.6),
        )


def test_discrete_dependent_exponential_prior():
    z = pi.bernoulli(0.4)
    x = pi.exponential(1 + z)
    y = pi.poisson(x)
    zs, xs = mixed.hmc.sample([z, x], y, 2, num_samples=30000, step_size=0.2, seed=19)
    zs, xs = zs[1000:], xs[1000:]
    rates = np.array([1.0, 2.0])
    weights = probabilities(np.log([0.6, 0.4]) + np.log(rates / (rates + 1) ** 3))
    check_discrete(zs, np.arange(2)[:, None], weights)
    for k in range(2):
        check_scalar(xs[zs == k], stats.gamma(3, scale=1 / (rates[k] + 1)))


def test_discrete_scan_posterior():
    z = pi.scan(lambda previous: pi.bernoulli_logit(-0.3 + 0.8 * previous), 4)(pi.constant(0))
    y = pi.normal(z, 0.8)
    observed = np.array([0.1, 0.9, 0.7, 0.2])
    samples = mixed.hmc.sample(z, y, observed, num_samples=30000, seed=23)[1000:]
    states = np.array(list(itertools.product([0, 1], repeat=4)))
    previous = np.column_stack([np.zeros(len(states)), states[:, :-1]])
    weights = probabilities(
        np.sum(
            stats.bernoulli.logpmf(states, special.expit(-0.3 + 0.8 * previous))
            + stats.norm.logpdf(observed, states, 0.8),
            axis=1,
        )
    )
    check_discrete(samples, states, weights)


def test_categorical_scan_posterior():
    transition = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]])
    z = pi.scan(lambda previous: pi.categorical(pi.constant(transition)[previous, :]), 3)(
        pi.constant(0)
    )
    y = pi.normal(z, 0.9)
    observed = np.array([0.3, 1.2, 1.7])
    samples = mixed.hmc.sample(z, y, observed, num_samples=30000, seed=29)[1000:]
    states = np.array(list(itertools.product(range(3), repeat=3)))
    previous = np.column_stack([np.zeros(len(states), dtype=int), states[:, :-1]])
    weights = probabilities(
        np.sum(
            np.log(transition[previous, states]) + stats.norm.logpdf(observed, states, 0.9), axis=1
        )
    )
    check_discrete(samples, states, weights)


def test_nested_vmap_posterior_and_singleton_binomial_support():
    p = np.array([[0.2, 0.6], [0.7, 0.4]])
    z = pi.bernoulli(p)
    y = pi.normal(z, 0.9)
    observed = np.array([[0.1, 0.9], [0.4, 1.2]])
    samples = mixed.hmc.sample(z, y, observed, num_samples=24000, seed=31)[1000:]
    states = np.array(list(itertools.product([0, 1], repeat=4)))
    weights = probabilities(
        np.sum(
            stats.bernoulli.logpmf(states, p.ravel())
            + stats.norm.logpdf(observed.ravel(), states, 0.9),
            axis=1,
        )
    )
    check_discrete(samples, states, weights)
    n = np.array([0, 1, 3])
    z = pi.binomial(n, 0.4)
    y = pi.normal(z, 0.8)
    observed = np.array([0.1, 0.8, 1.7])
    samples = mixed.hmc.sample(z, y, observed, num_samples=24000, seed=37)[1000:]
    states = np.array(list(itertools.product(range(1), range(2), range(4))))
    weights = probabilities(
        np.sum(
            stats.binom.logpmf(states, n, 0.4) + stats.norm.logpdf(observed, states, 0.8), axis=1
        )
    )
    check_discrete(samples, states, weights)


def test_vmap_of_discrete_scans_with_continuous_parameter():
    coefficient = pi.normal(-0.2, 0.7)

    def trajectory(start):
        return pi.scan(lambda previous: pi.bernoulli_logit(coefficient + 0.6 * previous), 3)(start)

    z = pi.vmap(trajectory)(pi.constant([0, 1]))
    y = pi.normal(z, 0.9)
    observed = np.array([[0.1, 0.7, 0.3], [0.9, 0.2, 0.8]])
    cs, zs = mixed.hmc.sample(
        [coefficient, z], y, observed, num_samples=30000, step_size=0.2, seed=41
    )
    cs, zs = cs[1000:], zs[1000:]
    states = np.array(list(itertools.product([0, 1], repeat=6))).reshape(-1, 2, 3)
    previous = np.concatenate(
        [np.broadcast_to([0, 1], (len(states), 2))[:, :, None], states[:, :, :-1]], axis=2
    )
    likelihood = stats.norm.logpdf(observed, states, 0.9).sum(axis=(1, 2))

    def joint(c):
        logits = c + 0.6 * previous
        return np.exp(
            stats.norm.logpdf(c, -0.2, 0.7)
            + likelihood
            + (states * logits - np.logaddexp(0, logits)).sum(axis=(1, 2))
        )

    weights = integrate.quad_vec(joint, -8, 8, epsabs=1e-10)[0]
    mass = weights.sum()
    weights /= mass
    check_discrete(zs, states.reshape(-1, 6), weights)
    mean = integrate.quad(lambda c: c * joint(c).sum(), -8, 8, epsabs=1e-10)[0] / mass
    variance = (
        integrate.quad(lambda c: (c - mean) ** 2 * joint(c).sum(), -8, 8, epsabs=1e-10)[0] / mass
    )
    check_moments(cs, mean, variance)


def test_support_building_and_constant_evaluation():
    theta = pi.normal(0, 1)
    distributions = [
        (pi.bernoulli(0.3), np.array(2)),
        (pi.categorical([0.2, 0.3, 0.5]), np.array(3)),
        (pi.binomial(pi.add(1, 2), 0.4), np.array(4)),
        (pi.beta_binomial(3, 1.7, 2.3), np.array(4)),
        (pi.multinomial(3, [0.2, 0.5, 0.3]), np.array([4, 4, 4])),
        (pi.composite(lambda n: pi.binomial(n + 1, 0.4))(pi.constant(2)), np.array(4)),
        (pi.composite(lambda p: pi.bernoulli(p + 0.1))(pi.constant([0.2, 0.3])), np.array([2, 2])),
        (pi.bernoulli(np.array([[0.2, 0.3], [0.6, 0.7]])), np.full((2, 2), 2)),
        (
            pi.scan(lambda previous: pi.binomial(3, pi.inv_logit(theta + 0.2 * previous)), 4)(
                pi.constant(0)
            ),
            np.full(4, 4),
        ),
        (
            pi.scan(
                lambda previous: pi.categorical(
                    pi.constant([[0.2, 0.3, 0.5], [0.3, 0.3, 0.4], [0.1, 0.6, 0.3]])[previous, :]
                ),
                1,
                simplify=False,
            )(pi.constant(0)),
            np.array([3]),
        ),
    ]
    for rv, expected in distributions:
        sizes = mixed.fixed_discrete_support_size(rv)
        assert sizes.shape == rv.shape
        np.testing.assert_array_equal(sizes, expected)
    random_count = pi.binomial(pi.bernoulli(0.4), 0.5)
    support = mixed.discrete_support_size(random_count)
    assert support.parents[0] is random_count.parents[0]
    with pytest.raises(ValueError, match="random"):
        mixed.fixed_discrete_support_size(random_count)
    with pytest.raises(ValueError, match="random"):
        mixed.fixed_discrete_support_size(
            pi.scan(lambda previous: pi.binomial(previous, 0.5), 3)(pi.constant(2))
        )
    np.testing.assert_array_equal(
        mixed.fixed_discrete_support_size(
            pi.scan(lambda previous: pi.binomial(previous, 0.5), 1)(pi.constant(2))
        ),
        [3],
    )
    for rv in [pi.poisson(2)]:
        with pytest.raises(NotImplementedError):
            mixed.fixed_discrete_support_size(rv)


def test_selected_gradients_and_cache_reuse():
    x = pi.normal(0, 1)
    z = pi.bernoulli_logit(x)
    y = pi.normal(x + z, 0.7)
    plan, _, _ = prepare([x, z, y], fixed={y: [0.8]})
    values = [[0.2], [1.0]]
    value, gradient = plan.value_and_grad(values, 1)
    expected = (
        stats.norm.logpdf(0.2)
        + stats.bernoulli.logpmf(1, special.expit(0.2))
        + stats.norm.logpdf(0.8, 1.2, 0.7)
    )
    np.testing.assert_allclose(value, expected)
    np.testing.assert_allclose(gradient, [[-0.2 + 1 - special.expit(0.2) + (0.8 - 1.2) / 0.49]])
    first = plan.sample_mixed_hmc(values, 1, [2], 1000, 0.8, 43)
    again = plan.sample_mixed_hmc(values, 1, [2], 1000, 0.8, 43)
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    assert np.any(first[1]) and np.any(np.logical_not(first[1]))
    assert np.any(first[5])
    np.testing.assert_allclose(plan.value_and_grad(values, 1)[0], expected)
    # A different selection rebuilds the cache rather than reusing the prefix gradient.
    all_value, all_gradient = plan.value_and_grad(values)
    np.testing.assert_allclose(all_value, expected)
    assert len(all_gradient) == 2
    np.testing.assert_allclose(plan.value_and_grad(values, 1)[1], gradient)


def test_native_transition_probabilities_and_zero_mass_proposals():
    z = pi.categorical([0.15, 0.25, 0.6])
    plan, _, _ = prepare([z])
    result = plan.sample_mixed_hmc([[0.0]], 0, [3], 60000, 0.1, 47)
    draws = np.asarray(result[0])[:, 0].astype(int)
    old = np.r_[0, draws[:-1]]
    expected = np.zeros((3, 3))
    prior = np.array([0.15, 0.25, 0.6])
    for i in range(3):
        for j in range(3):
            if i != j:
                expected[i, j] = 0.5 * min(1, prior[j] / prior[i])
        expected[i, i] = 1 - expected[i].sum()
    empirical = np.array([[np.mean(draws[old == i] == j) for j in range(3)] for i in range(3)])
    np.testing.assert_allclose(empirical, expected, atol=0.025, rtol=0)
    np.testing.assert_array_equal(result[5], draws != old)
    assert not np.any(result[4])
    z = pi.bernoulli(0.0)
    plan, _, _ = prepare([z])
    result = plan.sample_mixed_hmc([[0.0]], 0, [2], 100, 0.1, 53)
    np.testing.assert_array_equal(result[0], np.zeros((100, 1)))
    np.testing.assert_array_equal(result[5], np.zeros(100))


def test_fair_binary_fixed_sweep_has_documented_two_state_cycle():
    z = pi.bernoulli([0.5, 0.5])
    plan, _, _ = prepare([z])
    result = plan.sample_mixed_hmc([[0.0, 0.0]], 0, [2, 2], 8, 0.1, 59)
    np.testing.assert_array_equal(result[0], np.tile([[1.0, 1.0], [0.0, 0.0]], (4, 1)))


def test_pure_continuous_parity_and_shapes():
    x = pi.beta(2, 3)
    y = pi.bernoulli(x)
    expected = rust.hmc.sample([x, x], y, 1, num_samples=100, seed=61)
    actual = mixed.hmc.sample([x, x], y, 1, num_samples=100, seed=61)
    np.testing.assert_array_equal(actual, expected)
    z = pi.categorical([0.2, 0.5, 0.3])
    y = pi.normal(z, 0.8)
    assert mixed.hmc.sample(z, y, 0.9, num_samples=0).shape == (0,)
    first = mixed.hmc.sample(z, y, 0.9, num_samples=100, seed=67)
    again = mixed.hmc.sample(z, y, 0.9, num_samples=100, seed=67)
    np.testing.assert_array_equal(first, again)
    assert mixed.sample_flat([], [], [], num_samples=3) == []
    assert mixed.hmc.sample({"a": (), "b": []}) == {"a": (), "b": []}
    np.testing.assert_array_equal(mixed.hmc.sample(z, z, 2, num_samples=10), np.full(10, 2))


def test_native_validation():
    x = pi.normal(0, 1)
    z = pi.binomial(2, 0.4)
    plan, _, _ = prepare([x, z])
    for initial, count, sizes in [
        ([[0.0], [1.0]], 3, [3]),
        ([[0.0], [1.0]], 1, []),
        ([[0.0], [1.0]], 1, [0]),
        ([[0.0], [1.0]], 1, [3, 3]),
        ([[0.0], [0.5]], 1, [3]),
        ([[0.0], [3.0]], 1, [3]),
        ([[0.0], [1.0]], 1, [2**53 + 1]),
        ([[np.nan], [1.0]], 1, [3]),
    ]:
        with pytest.raises(ValueError):
            plan.sample_mixed_hmc(initial, count, sizes, 1, 0.1, 0)
    for step in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError, match="step_size"):
            plan.sample_mixed_hmc([[0.0], [1.0]], 1, [3], 1, step, 0)
    # Errors do not leave the cached gradient's signature bound to continuous inputs only.
    with pytest.raises(ValueError):
        plan.sample_mixed_hmc([[1e200], [1.0]], 1, [3], 1, 0.1, 0)
    assert np.isfinite(plan.value_and_grad([[0.0], [1.0]], 1)[0])
    with pytest.raises(ValueError):
        plan.value_and_grad([[0.0], [1.0]], 3)
    z = pi.binomial(pi.bernoulli(0.4), 0.5)
    with pytest.raises(ValueError, match="random"):
        mixed.sample_flat([z], [], [], deferred=False)


def test_multivariate_covariance_changes_with_discrete_state():
    prior = np.array([0.6, 0.4])
    means = np.array([[-0.4, 0.2], [0.7, -0.3]])
    covariances = np.array([[[1.0, 0.3], [0.3, 0.8]], [[0.6, -0.15], [-0.15, 1.3]]])
    z = pi.bernoulli(0.4)
    covariance = pi.constant(covariances[0]) + z * (covariances[1] - covariances[0])
    mean = pi.constant(means[0]) + z * (means[1] - means[0])
    x = pi.multi_normal(mean, covariance)
    y = pi.normal(x, 0.7)
    observed = np.array([0.5, -0.1])
    xs, zs = mixed.hmc.sample([x, z], y, observed, num_samples=30000, step_size=0.18, seed=71)
    xs, zs = xs[1000:], zs[1000:]
    weights = probabilities(
        np.log(prior)
        + np.array(
            [
                stats.multivariate_normal.logpdf(
                    observed, means[k], covariances[k] + 0.49 * np.eye(2)
                )
                for k in range(2)
            ]
        )
    )
    check_discrete(zs, np.arange(2)[:, None], weights)
    for k in range(2):
        covariance = np.linalg.inv(np.linalg.inv(covariances[k]) + np.eye(2) / 0.49)
        mean = covariance @ (np.linalg.solve(covariances[k], means[k]) + observed / 0.49)
        check_moments(xs[zs == k], mean, covariance)


def test_truncated_prior_changes_with_discrete_state():
    means = np.array([-0.4, 0.7])
    z = pi.bernoulli(0.4)
    x = pi.truncated(pi.normal, -0.7, 1.5)(-0.4 + 1.1 * z, 0.8)
    y = pi.normal(x, 0.6)
    xs, zs = mixed.hmc.sample([x, z], y, 0.9, num_samples=30000, step_size=0.2, seed=73)
    xs, zs = xs[1000:], zs[1000:]
    variance = 1 / (1 / 0.64 + 1 / 0.36)
    posterior_means = variance * (means / 0.64 + 0.9 / 0.36)
    prior_mass = stats.norm.cdf((1.5 - means) / 0.8) - stats.norm.cdf((-0.7 - means) / 0.8)
    posterior_mass = stats.norm.cdf((1.5 - posterior_means) / np.sqrt(variance)) - stats.norm.cdf(
        (-0.7 - posterior_means) / np.sqrt(variance)
    )
    weights = probabilities(
        np.log([0.6, 0.4])
        + stats.norm.logpdf(0.9, means, 1.0)
        + np.log(posterior_mass / prior_mass)
    )
    check_discrete(zs, np.arange(2)[:, None], weights)
    assert np.all((xs > -0.7) & (xs < 1.5))
    for k in range(2):
        std = np.sqrt(variance)
        check_scalar(
            xs[zs == k],
            stats.truncnorm(
                (-0.7 - posterior_means[k]) / std,
                (1.5 - posterior_means[k]) / std,
                loc=posterior_means[k],
                scale=std,
            ),
        )


def test_gradient_binding_is_restored_after_initialization_and_refresh_errors():
    x = pi.normal(0, 1)
    z = pi.bernoulli(0.4)
    y = pi.normal(x ** (0.5 + 0.5 * z), 0.7)
    plan, _, _ = prepare([x, z, y], fixed={y: [0.3]})
    # At x=0,z=0 the density is finite but its continuous derivative is infinite.
    assert np.isfinite(plan.log_prob([[0.0], [0.0]]))
    with pytest.raises(ValueError):
        plan.sample_mixed_hmc([[0.0], [0.0]], 1, [2], 1, 0.1, 79)
    value, gradient = plan.value_and_grad([[0.25], [0.0]], 1)
    assert np.isfinite(value) and np.isfinite(gradient).all()
    # Starting at z=1 has a finite gradient; the accepted z=0 update invalidates it.
    assert np.isfinite(plan.value_and_grad([[0.0], [1.0]], 1)[0])
    with pytest.raises(ValueError):
        plan.sample_mixed_hmc([[0.0], [1.0]], 1, [2], 1, 0.1, 83)
    value, gradient = plan.value_and_grad([[0.25], [1.0]], 1)
    assert np.isfinite(value) and np.isfinite(gradient).all()
