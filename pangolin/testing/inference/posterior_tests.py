"""Models with independent analytical or numerical posterior references."""

from collections.abc import Callable, Sequence

import numpy as np
import pytest
from scipy import integrate, special, stats

from pangolin import interface as pi, ir
from .base import InferenceTestBase


def draw_posterior(
    sample_flat: Callable,
    variables: Sequence[ir.RV],
    observations: Sequence[ir.RV],
    values: Sequence[ir.ArrayLike],
) -> list[np.ndarray]:
    """Keep 5,000 draws after a fixed 1,000-draw settling period."""
    samples = sample_flat(list(variables), list(observations), list(values), num_samples=6000)
    assert len(samples) == len(variables)
    arrays = [np.asarray(sample) for sample in samples]
    for array, rv in zip(arrays, variables, strict=True):
        assert array.shape == (6000, *rv.shape)
        assert np.all(np.isfinite(array))
    return [array[1000:] for array in arrays]


def check_moments(samples: np.ndarray, mean: ir.ArrayLike, covariance: ir.ArrayLike) -> None:
    """Check all joint means and covariances, in units of the reference standard deviations."""
    mean = np.asarray(mean)
    samples = np.asarray(samples)
    assert samples.shape[1:] == mean.shape
    flat = samples.reshape(len(samples), -1)
    covariance = np.asarray(covariance).reshape(mean.size, mean.size)
    std = np.sqrt(np.diag(covariance))
    assert np.all(std > 0)
    np.testing.assert_allclose((flat.mean(0) - mean.ravel()) / std, 0, atol=0.1, rtol=0)
    actual = np.atleast_2d(np.cov(flat, rowvar=False))
    np.testing.assert_allclose((actual - covariance) / np.outer(std, std), 0, atol=0.15, rtol=0)


def check_scalar(samples: np.ndarray, reference) -> None:
    """Check scalar moments and posterior probability below three reference quantiles."""
    check_moments(samples, reference.mean(), reference.var())
    points = reference.ppf([0.2, 0.5, 0.8])
    actual = np.mean(samples[:, None] <= points, axis=0)
    np.testing.assert_allclose(actual, [0.2, 0.5, 0.8], atol=0.045, rtol=0)


def condition_gaussian(mean, covariance, design, noise, values):
    """Condition a NumPy Gaussian on linear observations with independent Gaussian noise."""
    gain = np.linalg.solve(design @ covariance @ design.T + noise, design @ covariance).T
    return mean + gain @ (values - design @ mean), covariance - gain @ design @ covariance


def check_quadrature(samples, log_density, lower=-np.inf, upper=np.inf, points=(-0.5, 0.5, 1.5)):
    """Normalize an independently specified scalar density and check moments and CDF values."""
    density = lambda x: np.exp(log_density(x))
    mass, error = integrate.quad(density, lower, upper, epsabs=1e-10, epsrel=1e-9)
    assert mass > 0 and error < 1e-7 * mass
    mean = integrate.quad(lambda x: x * density(x), lower, upper, epsabs=1e-10)[0] / mass
    variance = (
        integrate.quad(lambda x: (x - mean) ** 2 * density(x), lower, upper, epsabs=1e-10)[0] / mass
    )
    check_moments(samples, mean, variance)
    expected = [integrate.quad(density, lower, point, epsabs=1e-10)[0] / mass for point in points]
    actual = [np.mean(samples <= point) for point in points]
    np.testing.assert_allclose(actual, expected, atol=0.045, rtol=0)


class PosteriorTests(InferenceTestBase):
    """Inference conformance against known joint posteriors and predictive distributions."""

    @pytest.fixture(autouse=True)
    def posterior_seed(self):
        state = np.random.get_state()
        np.random.seed(2026)
        yield
        np.random.set_state(state)

    @pytest.fixture
    def discrete_support(self):
        if not self.supports_discrete:
            pytest.skip("Sampler does not support unobserved discrete RVs")

    # Finite discrete posteriors and a continuous mixture, checked by enumeration.

    @pytest.mark.parametrize(
        "op, parents, prior",
        [
            (ir.Bernoulli(), [0.35], stats.bernoulli(0.35)),
            (
                ir.Categorical(),
                [np.array([0.2, 0.5, 0.3])],
                stats.rv_discrete(values=(np.arange(3), [0.2, 0.5, 0.3])),
            ),
            (ir.Binomial(), [4, 0.4], stats.binom(4, 0.4)),
            (ir.BetaBinomial(), [5, 1.7, 2.3], stats.betabinom(5, 1.7, 2.3)),
        ],
    )
    def test_posterior_discrete_normal_observation(self, discrete_support, op, parents, prior):
        z = ir.RV(op, *[pi.constant(parent) for parent in parents])
        y = pi.normal(z, 0.9)
        [samples] = draw_posterior(self.sample_flat, [z], [y], [1.1])
        states = np.arange(int(prior.support()[1]) + 1)
        weights = prior.pmf(states) * stats.norm.pdf(1.1, states, 0.9)
        weights /= weights.sum()
        assert np.all(np.isin(samples, states))
        actual = np.mean(samples[:, None] == states, axis=0)
        np.testing.assert_allclose(actual, weights, atol=0.035, rtol=0)

    @pytest.mark.parametrize("rate, value", [(0.3, 0.1), (4.0, 2.3), (80.0, 87.0)])
    def test_posterior_poisson_normal_observation(self, discrete_support, rate, value):
        z = pi.poisson(rate)
        y = pi.normal(z, 1.5)
        [samples] = self.sample_flat([z], [y], [value], num_samples=21000)
        samples = np.asarray(samples)[1000:]
        states = np.arange(int(stats.poisson.ppf(1 - 1e-12, rate)) + 1)
        weights = stats.poisson.pmf(states, rate) * stats.norm.pdf(value, states, 1.5)
        weights /= weights.sum()
        assert np.all(samples >= 0) and np.all(samples == np.floor(samples))
        np.testing.assert_allclose(
            np.mean(samples[:, None] == states, axis=0), weights, atol=0.035, rtol=0
        )
        mean = weights @ states
        check_moments(samples, mean, weights @ (states - mean) ** 2)

    def test_posterior_gamma_poisson_latents(self, discrete_support):
        rate = pi.gamma(2, 1)
        z = pi.poisson(rate)
        y = pi.normal(z, 1.1)
        rates, zs = draw_posterior(self.sample_flat, [rate, z], [y], [2.3])
        states = np.arange(60)
        weights = stats.nbinom.pmf(states, 2, 0.5) * stats.norm.pdf(2.3, states, 1.1)
        weights /= weights.sum()
        assert np.all(zs >= 0) and np.all(zs == np.floor(zs))
        np.testing.assert_allclose(
            np.mean(zs[:, None] == states, axis=0), weights, atol=0.035, rtol=0
        )
        mean_z = weights @ states
        var_z = weights @ (states - mean_z) ** 2
        check_moments(
            np.column_stack([rates, zs]),
            [(2 + mean_z) / 2, mean_z],
            [[(2 + mean_z + var_z) / 4, var_z / 2], [var_z / 2, var_z]],
        )

    def test_posterior_poisson_scan(self, discrete_support):
        z = pi.scan(lambda previous: pi.poisson(0.7 + 0.4 * previous), 3)(pi.constant(1))
        y = pi.normal(z, 0.9)
        values = np.array([0.3, 1.8, 0.7])
        [samples] = draw_posterior(self.sample_flat, [z], [y], [values])
        states = np.array(list(np.ndindex(11, 11, 11)))
        previous = np.column_stack([np.ones(len(states)), states[:, :-1]])
        weights = np.prod(
            stats.poisson.pmf(states, 0.7 + 0.4 * previous) * stats.norm.pdf(values, states, 0.9),
            axis=1,
        )
        weights /= weights.sum()
        assert np.all(samples >= 0) and np.all(samples < 11)
        assert np.all(samples == np.floor(samples))
        indices = samples.astype(int) @ np.array([121, 11, 1])
        actual = np.bincount(indices, minlength=len(states)) / len(samples)
        np.testing.assert_allclose(actual, weights, atol=0.035, rtol=0)
        mean = weights @ states
        centered = states - mean
        check_moments(samples, mean, centered.T @ (weights[:, None] * centered))

    @pytest.mark.parametrize("representation", ["primitive", "composite"])
    def test_posterior_multinomial_counts(self, discrete_support, representation):
        n, p = 5, np.array([0.2, 0.5, 0.3])
        if representation == "primitive":
            z = pi.multinomial(n, p)
        else:
            z = pi.composite(lambda n, logits: pi.multinomial(n + 1, pi.softmax(logits)))(
                pi.constant(n - 1), pi.constant(np.log(p))
            )
        y = pi.normal(z, 0.9)
        values = np.array([1.4, 2.1, 1.0])
        [samples] = draw_posterior(self.sample_flat, [z], [y], [values])
        states = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)])
        weights = stats.multinomial.pmf(states, n, p) * stats.norm.pdf(values, states, 0.9).prod(1)
        weights /= weights.sum()
        assert np.all(samples >= 0) and np.all(samples == np.floor(samples))
        np.testing.assert_array_equal(samples.sum(1), np.full(len(samples), n))
        actual = np.mean(np.all(samples[:, None, :] == states, axis=2), axis=0)
        np.testing.assert_allclose(actual, weights, atol=0.035, rtol=0)
        mean = weights @ states
        centered = states - mean
        check_moments(samples, mean, centered.T @ (weights[:, None] * centered))

    def test_posterior_multinomial_scan(self, discrete_support):
        start = np.array([1, 1])
        z = pi.scan(lambda previous: pi.multinomial(2, (previous + 0.5) / 3), 3)(pi.constant(start))
        y = pi.normal(z, 0.9)
        values = np.array([[0.3, 1.5], [1.0, 0.8], [1.6, 0.2]])
        [samples] = draw_posterior(self.sample_flat, [z], [y], [values])
        first = np.array(list(np.ndindex(3, 3, 3)))
        states = np.stack([first, 2 - first], axis=-1)
        previous = np.concatenate(
            [np.broadcast_to(start, (len(states), 1, 2)), states[:, :-1]], axis=1
        )
        weights = np.prod(stats.multinomial.pmf(states, 2, (previous + 0.5) / 3), axis=1)
        weights *= stats.norm.pdf(values, states, 0.9).prod(axis=(1, 2))
        weights /= weights.sum()
        assert np.all(samples >= 0) and np.all(samples == np.floor(samples))
        np.testing.assert_array_equal(samples.sum(2), np.full(samples.shape[:2], 2))
        actual = np.mean(np.all(samples[:, None, :, :] == states, axis=(2, 3)), axis=0)
        np.testing.assert_allclose(actual, weights, atol=0.035, rtol=0)
        flat = states.reshape(len(states), -1)
        mean = weights @ flat
        centered = flat - mean
        check_moments(
            samples.reshape(len(samples), -1), mean, centered.T @ (weights[:, None] * centered)
        )

    def test_posterior_dirichlet_multinomial_latents(self, discrete_support):
        alpha = np.array([2.0, 3.0, 4.0])
        p = pi.dirichlet(alpha)
        z = pi.multinomial(4, p)
        y = pi.normal(z, 1.0)
        values = np.array([0.6, 1.8, 1.6])
        ps, zs = draw_posterior(self.sample_flat, [p, z], [y], [values])
        states = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)])
        log_prior = (
            special.gammaln(5)
            - special.gammaln(states + 1).sum(1)
            + special.gammaln(alpha.sum())
            - special.gammaln(alpha.sum() + 4)
            + (special.gammaln(alpha + states) - special.gammaln(alpha)).sum(1)
        )
        weights = np.exp(log_prior) * stats.norm.pdf(values, states).prod(1)
        weights /= weights.sum()
        np.testing.assert_allclose(
            np.mean(np.all(zs[:, None, :] == states, axis=2), axis=0), weights, atol=0.035, rtol=0
        )
        assert np.all(zs >= 0) and np.all(zs == np.floor(zs))
        np.testing.assert_array_equal(zs.sum(1), np.full(len(zs), 4))
        assert np.all(ps > 0)
        np.testing.assert_allclose(ps.sum(1), 1, atol=2e-6)
        mean_z = weights @ states
        centered = states - mean_z
        cov_z = centered.T @ (weights[:, None] * centered)
        total = alpha.sum() + 4
        means_p = (alpha + states) / total
        cov_p = (
            sum(
                weight * (np.diag(mean) - np.outer(mean, mean)) / (total + 1)
                for weight, mean in zip(weights, means_p, strict=True)
            )
            + cov_z / total**2
        )
        check_moments(
            np.column_stack([ps, zs]),
            np.r_[(alpha + mean_z) / total, mean_z],
            np.block([[cov_p, cov_z / total], [cov_z / total, cov_z]]),
        )

    @pytest.mark.parametrize("family", ["binomial", "beta_binomial", "multinomial"])
    def test_posterior_observed_random_count(self, discrete_support, family):
        n = pi.binomial(6, 0.5)
        states = np.arange(7)
        if family == "binomial":
            y, value = pi.binomial(n, 0.4), 2
            likelihood = stats.binom.pmf(value, states, 0.4)
        elif family == "beta_binomial":
            y, value = pi.beta_binomial(n, 1.7, 2.3), 2
            likelihood = stats.betabinom.pmf(value, states, 1.7, 2.3)
        else:
            y, value = pi.multinomial(n, [0.2, 0.5, 0.3]), np.array([1, 2, 0])
            likelihood = (states == value.sum()).astype(float)
        [samples] = draw_posterior(self.sample_flat, [n], [y], [value])
        weights = stats.binom.pmf(states, 6, 0.5) * likelihood
        weights /= weights.sum()
        assert np.all(np.isin(samples, states))
        np.testing.assert_allclose(
            np.mean(samples[:, None] == states, axis=0), weights, atol=0.035, rtol=0
        )

    def test_posterior_discrete_scan(self, discrete_support):
        z = pi.scan(lambda previous: pi.bernoulli(0.2 + 0.5 * previous), 3)(pi.constant(0))
        y = pi.normal(z, 0.8)
        values = np.array([0.1, 0.9, 0.6])
        [samples] = draw_posterior(self.sample_flat, [z], [y], [values])
        states = np.array(list(np.ndindex(2, 2, 2)))
        previous = np.column_stack([np.zeros(len(states)), states[:, :-1]])
        weights = np.prod(
            stats.bernoulli.pmf(states, 0.2 + 0.5 * previous) * stats.norm.pdf(values, states, 0.8),
            axis=1,
        )
        weights /= weights.sum()
        assert np.all(np.isin(samples, [0, 1]))
        actual = np.mean(np.all(samples[:, None, :] == states, axis=2), axis=0)
        np.testing.assert_allclose(actual, weights, atol=0.035, rtol=0)

    def test_posterior_discrete_gaussian_mixture(self, discrete_support):
        z = pi.bernoulli(0.35)
        x = pi.normal(z, 0.8)
        y = pi.normal(x, 0.7)
        zs, xs = draw_posterior(self.sample_flat, [z, x], [y], [0.6])
        states = np.array([0, 1])
        weights = np.array([0.65, 0.35]) * stats.norm.pdf(0.6, states, np.sqrt(0.8**2 + 0.7**2))
        weights /= weights.sum()
        assert np.all(np.isin(zs, states))
        np.testing.assert_allclose(np.mean(zs[:, None] == states, axis=0), weights, atol=0.035)
        variance = 1 / (1 / 0.8**2 + 1 / 0.7**2)
        means = variance * (states / 0.8**2 + 0.6 / 0.7**2)
        for state in states:
            check_scalar(xs[zs == state], stats.norm(means[state], np.sqrt(variance)))
        mean_z, mean_x = weights @ states, weights @ means
        covariance = weights @ (states * means) - mean_z * mean_x
        check_moments(
            np.column_stack([zs, xs]),
            np.array([mean_z, mean_x]),
            np.array(
                [
                    [mean_z * (1 - mean_z), covariance],
                    [covariance, variance + weights @ (means - mean_x) ** 2],
                ]
            ),
        )

    # Gaussian models: scalar, vector, hierarchical, and shared-parent graphs.

    @pytest.mark.parametrize("precision", [False, True])
    def test_posterior_normal_heteroscedastic(self, precision):
        mean, variance = -0.4, 1.3**2
        scales = np.array([0.6, 0.9, 1.1])
        values = np.array([1.2, 0.8, -0.1])
        x = pi.normal(mean, np.sqrt(variance))
        y = pi.normal_prec(x, 1 / scales**2) if precision else pi.normal(x, scales)
        [samples] = draw_posterior(self.sample_flat, [x], [y], [values])
        posterior_var = 1 / (1 / variance + np.sum(1 / scales**2))
        posterior_mean = posterior_var * (mean / variance + np.sum(values / scales**2))
        check_scalar(samples, stats.norm(posterior_mean, np.sqrt(posterior_var)))

    def test_posterior_normal_multiple_observations(self):
        x = pi.normal(0.3, 1.2)
        first, second = pi.normal(x, 0.7), pi.normal(2 * x - 0.4, 0.9)
        [samples] = draw_posterior(self.sample_flat, [x], [first, second], [1.1, 0.2])
        variance = 1 / (1 / 1.2**2 + 1 / 0.7**2 + 4 / 0.9**2)
        mean = variance * (0.3 / 1.2**2 + 1.1 / 0.7**2 + 2 * 0.6 / 0.9**2)
        check_scalar(samples, stats.norm(mean, np.sqrt(variance)))

    def test_posterior_correlated_multivariate_normal(self):
        mean = np.array([0.4, -0.6])
        covariance = np.array([[1.3, 0.65], [0.65, 1.0]])
        noise = np.array([[0.5, -0.15], [-0.15, 0.7]])
        values = np.array([1.1, 0.3])
        x = pi.multi_normal(mean, covariance)
        y = pi.multi_normal(x, noise)
        [samples] = draw_posterior(self.sample_flat, [x], [y], [values])
        posterior_mean, posterior_cov = condition_gaussian(
            mean, covariance, np.eye(2), noise, values
        )
        check_moments(samples, posterior_mean, posterior_cov)

    def test_posterior_linear_regression(self):
        design = np.array([[1.0, -1.0, 0.2], [1.0, 0.3, -0.7], [1.0, 1.2, 0.6], [1.0, 0.5, 1.4]])
        prior_mean = np.array([0.2, -0.3, 0.4])
        prior_cov = np.array([[1.0, 0.2, 0.1], [0.2, 0.8, -0.1], [0.1, -0.1, 1.2]])
        values = np.array([1.1, -0.4, 0.7, 1.8])
        scales = np.array([0.7, 0.8, 0.6, 0.9])
        weights = pi.multi_normal(prior_mean, prior_cov)
        y = pi.normal(pi.constant(design) @ weights, scales)
        [samples] = draw_posterior(self.sample_flat, [weights], [y], [values])
        mean, covariance = condition_gaussian(
            prior_mean, prior_cov, design, np.diag(scales**2), values
        )
        check_moments(samples, mean, covariance)

    def test_posterior_gaussian_hierarchy(self):
        population = pi.normal(-0.3, 0.8)
        groups = pi.normal(population, np.array([0.6, 0.9, 1.1]))
        scales = np.array([0.5, 0.7, 0.4])
        values = np.array([0.9, -0.8, 0.4])
        y = pi.normal(groups, scales)
        pop_samples, group_samples = draw_posterior(
            self.sample_flat, [population, groups], [y], [values]
        )
        prior_mean = np.full(4, -0.3)
        prior_cov = 0.8**2 * np.ones((4, 4)) + np.diag([0, 0.6**2, 0.9**2, 1.1**2])
        mean, covariance = condition_gaussian(
            prior_mean, prior_cov, np.eye(4)[1:], np.diag(scales**2), values
        )
        check_moments(np.column_stack([pop_samples, group_samples]), mean, covariance)

    @pytest.mark.parametrize("representation", ["scalar", "vector", "composite"])
    def test_posterior_gaussian_collider(self, representation):
        # Observing their sum induces negative posterior correlation between independent causes.
        if representation == "vector":
            x = pi.multi_normal(np.array([-0.2, 0.4]), np.diag([1.0, 0.8**2]))
            y = pi.normal(x[0] + 1.3 * x[1], 0.6)
            [samples] = draw_posterior(self.sample_flat, [x], [y], [1.5])
        else:
            a, b = pi.normal(-0.2, 1.0), pi.normal(0.4, 0.8)
            likelihood = lambda a, b: pi.normal(a + 1.3 * b, 0.6)
            if representation == "composite":
                likelihood = pi.composite(likelihood)
            y = likelihood(a, b)
            samples = np.column_stack(draw_posterior(self.sample_flat, [a, b], [y], [1.5]))
        mean, covariance = condition_gaussian(
            np.array([-0.2, 0.4]),
            np.diag([1.0, 0.8**2]),
            np.array([[1.0, 1.3]]),
            np.array([[0.6**2]]),
            np.array([1.5]),
        )
        check_moments(samples, mean, covariance)
        assert np.cov(samples.T)[0, 1] < 0

    def test_posterior_gaussian_intermediates_and_reconstruction(self):
        x = pi.normal(-0.2, 0.9)
        z = pi.normal(1.2 * x + 0.1, 0.7)
        y = pi.normal(-0.8 * z + 0.3 * x, 0.6)
        xs, zs, sums, squares = draw_posterior(self.sample_flat, [x, z, x + z, x * x], [y], [0.8])
        mean = np.array([-0.2, -0.14])
        covariance = np.array([[0.81, 1.2 * 0.81], [1.2 * 0.81, 1.2**2 * 0.81 + 0.49]])
        mean, covariance = condition_gaussian(
            mean, covariance, np.array([[0.3, -0.8]]), np.array([[0.36]]), np.array([0.8])
        )
        check_moments(np.column_stack([xs, zs]), mean, covariance)
        np.testing.assert_allclose(sums, xs + zs, atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(squares, xs**2, atol=2e-6, rtol=2e-6)

    def test_posterior_observed_intermediate(self):
        x = pi.normal(0, 1)
        y = pi.normal(x, 0.7)
        z = pi.normal(y, 0.5)
        xs, ys, zs = draw_posterior(self.sample_flat, [x, y, z], [y, z], [1.2, -0.5])
        # Once y is observed, z supplies no further information about x.
        check_scalar(xs, stats.norm(1.2 / 1.49, np.sqrt(0.49 / 1.49)))
        np.testing.assert_allclose(ys, 1.2, atol=1e-7)
        np.testing.assert_allclose(zs, -0.5, atol=1e-7)

    # Conjugate models, including constrained and shape-changing latent spaces.

    @pytest.mark.parametrize("representation", ["scalar", "vmap", "nested_vmap"])
    def test_posterior_beta_bernoulli(self, representation):
        p = pi.beta(1.5, 3.5)
        values = np.array([[1, 1, 0], [1, 0, 1]])
        if representation == "scalar":
            observations = [pi.bernoulli(p) for _ in values.ravel()]
            given_values = list(values.ravel())
        elif representation == "vmap":
            observations = [ir.RV(ir.VMap(ir.Bernoulli(), (None,), 6), p)]
            given_values = [values.ravel()]
        else:
            op = ir.VMap(ir.VMap(ir.Bernoulli(), (None,), 3), (None,), 2)
            observations = [ir.RV(op, p)]
            given_values = [values]
        [samples] = draw_posterior(self.sample_flat, [p], observations, given_values)
        assert np.all((samples > 0) & (samples < 1))
        check_scalar(samples, stats.beta(5.5, 5.5))

    @pytest.mark.parametrize("values", [np.array([0, 0, 0]), np.array([2, 3, 4])])
    def test_posterior_beta_binomial(self, values):
        p = pi.beta(1.2, 1.8)
        counts = np.array([2, 3, 4])
        y = pi.binomial(counts, p)
        [samples] = draw_posterior(self.sample_flat, [p], [y], [values])
        check_scalar(samples, stats.beta(1.2 + values.sum(), 1.8 + counts.sum() - values.sum()))

    @pytest.mark.parametrize("multinomial", [False, True])
    def test_posterior_dirichlet(self, multinomial):
        alpha = np.array([2.0, 3.0, 4.0])
        p = pi.dirichlet(alpha)
        values = np.array([0, 1, 1, 2, 2, 2])
        counts = np.bincount(values, minlength=3)
        y = pi.multinomial(6, p) if multinomial else ir.RV(ir.VMap(ir.Categorical(), (None,), 6), p)
        [samples] = draw_posterior(self.sample_flat, [p], [y], [counts if multinomial else values])
        posterior = alpha + counts
        total = posterior.sum()
        covariance = (np.diag(posterior * total) - np.outer(posterior, posterior)) / (
            total**2 * (total + 1)
        )
        assert np.all(samples > 0)
        np.testing.assert_allclose(samples.sum(1), 1, atol=2e-6)
        check_moments(samples, posterior / total, covariance)
        for k in range(3):
            check_scalar(samples[:, k], stats.beta(posterior[k], total - posterior[k]))

    def test_posterior_gamma_poisson_exposures(self):
        rate = pi.gamma(2.5, 1.3)
        exposures = np.array([0.5, 1.2, 1.8])
        values = np.array([1, 3, 4])
        y = pi.poisson(exposures * rate)
        [samples] = draw_posterior(self.sample_flat, [rate], [y], [values])
        assert np.all(samples > 0)
        check_scalar(samples, stats.gamma(2.5 + values.sum(), scale=1 / (1.3 + exposures.sum())))

    def test_posterior_independent_gamma_poisson(self):
        shape, rate = np.array([2.0, 3.0, 4.0]), np.array([1.0, 1.5, 2.0])
        x = pi.gamma(shape, rate)
        y = pi.poisson(x)
        values = np.array([1, 4, 7])
        [samples] = draw_posterior(self.sample_flat, [x], [y], [values])
        posterior_shape, posterior_rate = shape + values, rate + 1
        check_moments(
            samples, posterior_shape / posterior_rate, np.diag(posterior_shape / posterior_rate**2)
        )
        for k in range(3):
            check_scalar(
                samples[:, k], stats.gamma(posterior_shape[k], scale=1 / posterior_rate[k])
            )

    def test_posterior_gamma_exponential(self):
        rate = pi.gamma(2.5, 1.2)
        y = ir.RV(ir.VMap(ir.Exponential(), (None,), 4), rate)
        values = np.array([0.2, 0.5, 0.8, 1.1])
        [samples] = draw_posterior(self.sample_flat, [rate], [y], [values])
        check_scalar(samples, stats.gamma(6.5, scale=1 / (1.2 + values.sum())))

    @pytest.mark.parametrize("precision_op", [False, True])
    def test_posterior_gamma_normal_precision(self, precision_op):
        precision = pi.gamma(3.0, 2.0)
        values = np.array([-0.2, 0.5, 1.4, 0.8])
        if precision_op:
            y = pi.vmap(pi.normal_prec, (None, None), axis_size=4)(0.4, precision)
        else:
            y = pi.vmap(pi.normal, (None, None), axis_size=4)(0.4, precision**-0.5)
        [samples] = draw_posterior(self.sample_flat, [precision], [y], [values])
        check_scalar(samples, stats.gamma(5.0, scale=1 / (2.0 + 0.5 * np.sum((values - 0.4) ** 2))))

    def test_posterior_normal_gamma(self):
        m0, k0, a0, b0 = -0.3, 1.5, 3.0, 2.0
        precision = pi.gamma(a0, b0)
        mean = pi.normal(m0, (k0 * precision) ** -0.5)
        y = pi.vmap(pi.normal, (None, None), axis_size=4)(mean, precision**-0.5)
        values = np.array([0.2, 0.8, -0.4, 1.1])
        means, precisions = draw_posterior(self.sample_flat, [mean, precision], [y], [values])
        n, average = len(values), values.mean()
        k, a = k0 + n, a0 + n / 2
        m = (k0 * m0 + n * average) / k
        b = b0 + 0.5 * np.sum((values - average) ** 2) + 0.5 * k0 * n / k * (average - m0) ** 2
        check_scalar(precisions, stats.gamma(a, scale=1 / b))
        check_scalar(means, stats.t(2 * a, loc=m, scale=np.sqrt(b / (a * k))))
        check_moments(
            np.column_stack([means, precisions]),
            np.array([m, a / b]),
            np.diag([b / (k * (a - 1)), a / b**2]),
        )
        np.testing.assert_allclose(np.mean(precisions * (means - m) ** 2), 1 / k, rtol=0.15)

    def test_posterior_wishart_precision(self):
        scale = np.array([[1.0, 0.2], [0.2, 0.8]])
        precision = pi.wishart(6.0, scale)
        y = pi.multi_normal(np.array([0.1, -0.2]), pi.inv(precision))
        values = np.array([0.8, -0.4])
        [samples] = draw_posterior(self.sample_flat, [precision], [y], [values])
        residual = values - np.array([0.1, -0.2])
        posterior_scale = np.linalg.inv(np.linalg.inv(scale) + np.outer(residual, residual))
        indices = list(np.ndindex(2, 2))
        covariance = np.array(
            [
                [
                    7
                    * (
                        posterior_scale[i, k] * posterior_scale[j, l]
                        + posterior_scale[i, l] * posterior_scale[j, k]
                    )
                    for k, l in indices
                ]
                for i, j in indices
            ]
        )
        assert np.all(np.linalg.eigvalsh(samples) > 0)
        np.testing.assert_allclose(samples, samples.swapaxes(1, 2), atol=2e-6)
        check_moments(samples, 7 * posterior_scale, covariance)
        for k in range(2):
            check_scalar(samples[:, k, k], stats.gamma(3.5, scale=2 * posterior_scale[k, k]))

    def test_posterior_normal_wishart(self):
        m0, k0, nu0 = np.array([0.2, -0.3]), 1.5, 6.0
        scale = np.array([[1.0, 0.2], [0.2, 0.8]])
        precision = pi.wishart(nu0, scale)
        mean = pi.multi_normal(m0, pi.inv(k0 * precision))
        y = pi.vmap(pi.multi_normal, (None, None), axis_size=3)(mean, pi.inv(precision))
        values = np.array([[0.8, -0.1], [-0.2, 0.4], [0.6, 0.9]])
        means, precisions = draw_posterior(self.sample_flat, [mean, precision], [y], [values])
        n, average = len(values), values.mean(0)
        k, nu = k0 + n, nu0 + n
        m = (k0 * m0 + n * average) / k
        centered = values - average
        inverse_scale = (
            np.linalg.inv(scale)
            + centered.T @ centered
            + k0 * n / k * np.outer(average - m0, average - m0)
        )
        posterior_scale = np.linalg.inv(inverse_scale)
        indices = list(np.ndindex(2, 2))
        covariance = np.array(
            [
                [
                    nu
                    * (
                        posterior_scale[i, a] * posterior_scale[j, b]
                        + posterior_scale[i, b] * posterior_scale[j, a]
                    )
                    for a, b in indices
                ]
                for i, j in indices
            ]
        )
        joint_covariance = np.zeros((6, 6))
        joint_covariance[:2, :2] = inverse_scale / (k * (nu - 3))
        joint_covariance[2:, 2:] = covariance
        check_moments(
            np.column_stack([means, precisions.reshape(len(precisions), 4)]),
            np.r_[m, (nu * posterior_scale).ravel()],
            joint_covariance,
        )
        assert np.all(np.linalg.eigvalsh(precisions) > 0)
        np.testing.assert_allclose(precisions, precisions.swapaxes(1, 2), atol=2e-6)
        residual = means - m
        quadratic = np.einsum("ni,nij,nj->n", residual, precisions, residual)
        np.testing.assert_allclose(quadratic.mean(), 2 / k, rtol=0.15)

    # State-space posteriors check correlations across time as well as marginal moments.

    @pytest.mark.parametrize("coefficient", [1.0, 0.6])
    def test_posterior_partially_observed_random_walk(self, coefficient):
        length, initial, drift, process_scale = 5, 0.4, -0.2, 0.5
        x = pi.scan(lambda last: pi.normal(coefficient * last + drift, process_scale), length)(
            pi.constant(initial)
        )
        observed_indices = np.array([0, 2, 4])
        y = pi.normal(x[observed_indices], np.array([0.6, 0.5, 0.7]))
        values = np.array([0.9, -0.5, 0.2])
        [samples] = draw_posterior(self.sample_flat, [x], [y], [values])
        mean = []
        last = initial
        for _ in range(length):
            last = coefficient * last + drift
            mean.append(last)
        loading = np.array(
            [
                [coefficient ** (t - s) if s <= t else 0 for s in range(length)]
                for t in range(length)
            ]
        )
        covariance = process_scale**2 * loading @ loading.T
        posterior_mean, posterior_cov = condition_gaussian(
            np.array(mean),
            covariance,
            np.eye(length)[observed_indices],
            np.diag([0.6**2, 0.5**2, 0.7**2]),
            values,
        )
        check_moments(samples, posterior_mean, posterior_cov)

    def test_posterior_multivariate_linear_dynamics(self):
        transition = np.array([[0.7, 0.2], [-0.1, 0.6]])
        process_cov = np.array([[0.4, 0.1], [0.1, 0.3]])
        features = np.array([[0.2, -0.1], [0.4, 0.3], [-0.2, 0.5], [0.1, -0.3]])
        initial = np.array([0.2, -0.4])
        x = pi.scan(
            lambda last, feature: pi.multi_normal(
                pi.constant(transition) @ last + feature, process_cov
            ),
            4,
        )(pi.constant(initial), pi.constant(features))
        noise = np.array([[0.3, -0.05], [-0.05, 0.4]])
        y = pi.vmap(pi.multi_normal, (0, None))(x, noise)
        values = np.array([[0.3, 0.1], [0.8, -0.2], [-0.4, 0.3], [0.2, 0.7]])
        [samples] = draw_posterior(self.sample_flat, [x], [y], [values])
        prior_mean, last = [], initial
        for feature in features:
            last = transition @ last + feature
            prior_mean.extend(last)
        loading = np.zeros((8, 8))
        for t in range(4):
            for s in range(t + 1):
                loading[2 * t : 2 * t + 2, 2 * s : 2 * s + 2] = np.linalg.matrix_power(
                    transition, t - s
                )
        covariance = loading @ np.kron(np.eye(4), process_cov) @ loading.T
        mean, covariance = condition_gaussian(
            np.array(prior_mean), covariance, np.eye(8), np.kron(np.eye(4), noise), values.ravel()
        )
        check_moments(samples, mean.reshape(4, 2), covariance)

    @pytest.mark.parametrize("ordering", ["vmap_scan", "scan_vmap"])
    def test_posterior_batched_trajectories(self, ordering):
        initial = np.array([0.2, -0.3])
        drifts = np.array([0.1, -0.2])
        scales = np.array([0.5, 0.7])
        values = np.array([[0.8, -0.1, 0.3], [-0.4, 0.6, -0.2]])
        if ordering == "vmap_scan":
            x = pi.vmap(
                lambda start, drift, scale: pi.scan(lambda last: pi.normal(last + drift, scale), 3)(
                    start
                )
            )(pi.constant(initial), pi.constant(drifts), pi.constant(scales))
        else:
            x = pi.scan(lambda last: pi.normal(last + drifts, scales), 3)(pi.constant(initial))
        y = pi.normal(x, 0.6)
        [samples] = draw_posterior(
            self.sample_flat, [x], [y], [values if ordering == "vmap_scan" else values.T]
        )
        if ordering == "scan_vmap":
            samples = samples.transpose(0, 2, 1)
        prior_mean = initial[:, None] + drifts[:, None] * np.arange(1, 4)
        covariance = np.kron(np.diag(scales**2), np.minimum.outer(np.arange(1, 4), np.arange(1, 4)))
        mean, covariance = condition_gaussian(
            prior_mean.ravel(), covariance, np.eye(6), 0.36 * np.eye(6), values.ravel()
        )
        check_moments(samples, mean.reshape(2, 3), covariance)

    def test_posterior_random_walk_unknown_drift(self):
        drift = pi.normal(-0.1, 0.6)
        x = pi.scan(lambda last: pi.normal(last + drift, 0.5), 4)(pi.constant(0.2))
        y = pi.normal(x, 0.7)
        values = np.array([0.3, -0.4, 0.8, 1.1])
        drifts, paths = draw_posterior(self.sample_flat, [drift, x], [y], [values])
        times = np.arange(1, 5)
        prior_mean = np.r_[-0.1, 0.2 - 0.1 * times]
        covariance = 0.36 * np.outer(np.r_[1, times], np.r_[1, times])
        covariance[1:, 1:] += 0.25 * np.minimum.outer(times, times)
        mean, covariance = condition_gaussian(
            prior_mean, covariance, np.eye(5)[1:], 0.49 * np.eye(4), values
        )
        check_moments(np.column_stack([drifts, paths]), mean, covariance)

    def test_posterior_observed_autoregression_coefficient(self):
        coefficient = pi.normal(0.3, 0.7)
        x = pi.scan(lambda previous: pi.normal(coefficient * previous + 0.1, 0.6), 4)(
            pi.constant(0.4)
        )
        values = np.array([0.8, -0.2, 0.5, 0.1])
        [samples] = draw_posterior(self.sample_flat, [coefficient], [x], [values])
        previous = np.r_[0.4, values[:-1]]
        variance = 1 / (1 / 0.7**2 + np.sum(previous**2) / 0.6**2)
        mean = variance * (0.3 / 0.7**2 + previous @ (values - 0.1) / 0.6**2)
        check_scalar(samples, stats.norm(mean, np.sqrt(variance)))

    # Transformed and truncated distributions, including parent-dependent transforms.

    @pytest.mark.parametrize("transform", ["exp", "negative_exp", "logit"])
    def test_posterior_bijected_normal(self, transform):
        if transform == "logit":
            x = pi.tforms.inv_logit(pi.normal)(-0.2, 0.8)
            coordinate = pi.logit(x)
        else:
            distribution = pi.tforms.exp(pi.normal)
            if transform == "negative_exp":
                distribution = pi.tforms.scale_by(-2)(distribution)
            x = distribution(-0.2, 0.8)
            coordinate = pi.log(x if transform == "exp" else -0.5 * x)
        y = pi.normal(coordinate, 0.6)
        xs, coordinates = draw_posterior(self.sample_flat, [x, coordinate], [y], [0.7])
        variance = 1 / (1 / 0.8**2 + 1 / 0.6**2)
        mean = variance * (-0.2 / 0.8**2 + 0.7 / 0.6**2)
        check_scalar(coordinates, stats.norm(mean, np.sqrt(variance)))
        expected = special.expit(coordinates) if transform == "logit" else np.exp(coordinates)
        if transform == "negative_exp":
            expected *= -2
        np.testing.assert_allclose(xs, expected, rtol=3e-6, atol=1e-6)
        if transform == "exp":
            check_scalar(xs, stats.lognorm(np.sqrt(variance), scale=np.exp(mean)))

    @pytest.mark.parametrize("bounds", [(-0.7, 1.2), (-0.7, None), (None, 1.2)])
    def test_posterior_truncated_normal(self, bounds):
        lo, hi = bounds
        x = pi.truncated(pi.normal, lo, hi)(-0.1, 0.9)
        y = pi.normal(x, 0.5)
        [samples] = draw_posterior(self.sample_flat, [x], [y], [0.8])
        lower, upper = -np.inf if lo is None else lo, np.inf if hi is None else hi
        variance = 1 / (1 / 0.9**2 + 1 / 0.5**2)
        mean = variance * (-0.1 / 0.9**2 + 0.8 / 0.5**2)
        std = np.sqrt(variance)
        assert np.all((samples > lower) & (samples < upper))
        check_scalar(
            samples,
            stats.truncnorm((lower - mean) / std, (upper - mean) / std, loc=mean, scale=std),
        )

    def test_posterior_parent_dependent_uniform(self):
        a = pi.normal(0, 1)
        x = pi.uniform(a, a + 2)
        y = pi.normal(x, 0.7)
        a_samples, x_samples = draw_posterior(self.sample_flat, [a, x], [y], [0.5])
        assert np.all((x_samples > a_samples) & (x_samples < a_samples + 2))
        # Write x=a+u. The posterior of u is a truncated N(0.5, 1.49).
        u = stats.truncnorm(-0.5 / np.sqrt(1.49), 1.5 / np.sqrt(1.49), loc=0.5, scale=np.sqrt(1.49))
        k, conditional_var = 1 / 1.49, 0.49 / 1.49
        mean = np.array([k * (0.5 - u.mean()), k * 0.5 + (1 - k) * u.mean()])
        covariance = conditional_var * np.ones((2, 2)) + u.var() * np.outer(
            [-k, 1 - k], [-k, 1 - k]
        )
        check_moments(np.column_stack([a_samples, x_samples]), mean, covariance)
        check_scalar(x_samples - a_samples, u)

    # Small nonconjugate models with SciPy quadrature references.

    def test_posterior_logistic_intercept(self):
        x = pi.normal(-0.2, 1.1)
        offsets = np.array([-0.7, 0.2, 0.6, 1.0])
        values = np.array([0, 1, 1, 1])
        y = pi.bernoulli_logit(x + offsets)
        [samples] = draw_posterior(self.sample_flat, [x], [y], [values])

        def log_density(x):
            logits = x + offsets
            return stats.norm.logpdf(x, -0.2, 1.1) + np.sum(
                values * logits - np.logaddexp(0, logits)
            )

        check_quadrature(samples, log_density)

    def test_posterior_poisson_log_rate(self):
        x = pi.normal(0.2, 0.8)
        exposures = np.array([0.4, 0.8, 1.3])
        values = np.array([1, 2, 3])
        y = pi.poisson(pi.exp(x) * exposures)
        [samples] = draw_posterior(self.sample_flat, [x], [y], [values])
        # Integrate over a finite interval whose omitted normal-prior tails are < 1e-20.
        check_quadrature(
            samples,
            lambda x: stats.norm.logpdf(x, 0.2, 0.8)
            + np.sum(stats.poisson.logpmf(values, np.exp(x) * exposures)),
            -8,
            8,
            points=(-0.2, 0.5, 1.0),
        )

    def test_posterior_positive_noise_scale(self):
        excess = pi.exponential(1.3)
        y = pi.vmap(pi.normal, (None, None), axis_size=3)(0.2, 0.3 + excess)
        values = np.array([-0.4, 0.8, 1.1])
        [samples] = draw_posterior(self.sample_flat, [excess], [y], [values])
        assert np.all(samples > 0)
        check_quadrature(
            samples,
            lambda x: stats.expon.logpdf(x, scale=1 / 1.3)
            + np.sum(stats.norm.logpdf(values, 0.2, 0.3 + x)),
            0,
            np.inf,
            points=(0.2, 0.6, 1.2),
        )

    def test_posterior_truncated_likelihood(self):
        location = pi.normal(0, 1)
        y = pi.vmap(pi.truncated(pi.normal, 0, 1.5), (None, None), axis_size=4)(location, 0.7)
        values = np.array([0.05, 0.2, 0.35, 0.8])
        [samples] = draw_posterior(self.sample_flat, [location], [y], [values])

        def log_density(loc):
            return (
                stats.norm.logpdf(loc)
                + stats.truncnorm.logpdf(
                    values, -loc / 0.7, (1.5 - loc) / 0.7, loc=loc, scale=0.7
                ).sum()
            )

        check_quadrature(samples, log_density, -8, 8)

    def test_posterior_truncated_bijected_likelihood(self):
        location = pi.normal(0, 0.8)
        likelihood = pi.truncated(pi.tforms.exp(pi.normal), 0.6, 2.5)
        y = pi.vmap(likelihood, (None, None), axis_size=3)(location, 0.6)
        values = np.array([0.8, 1.3, 2.0])
        [samples] = draw_posterior(self.sample_flat, [location], [y], [values])

        def log_density(loc):
            log_values = np.log(values)
            return (
                stats.norm.logpdf(loc, 0, 0.8)
                + stats.truncnorm.logpdf(
                    log_values,
                    (np.log(0.6) - loc) / 0.6,
                    (np.log(2.5) - loc) / 0.6,
                    loc=loc,
                    scale=0.6,
                ).sum()
                - log_values.sum()
            )

        check_quadrature(samples, log_density, -5, 5)

    def test_posterior_truncated_scan_likelihood(self):
        coefficient = pi.normal(0.4, 0.6)

        def step(previous):
            return pi.truncated(pi.normal, previous - 0.6, previous + 0.5)(
                coefficient * previous + 0.2, 0.5
            )

        y = pi.scan(step, 4)(pi.constant(0.1))
        values = np.array([0.2, 0.5, 0.4, 0.8])
        [samples] = draw_posterior(self.sample_flat, [coefficient], [y], [values])
        previous = np.r_[0.1, values[:-1]]

        def log_density(a):
            means = a * previous + 0.2
            return (
                stats.norm.logpdf(a, 0.4, 0.6)
                + stats.truncnorm.logpdf(
                    values,
                    (previous - 0.6 - means) / 0.5,
                    (previous + 0.5 - means) / 0.5,
                    loc=means,
                    scale=0.5,
                ).sum()
            )

        check_quadrature(samples, log_density, -6, 6)

    def test_posterior_scanned_exponential_rates(self):
        x = ir.RV(ir.Scan(ir.Exponential(), 3, ()), pi.constant(1.0))
        y = pi.poisson(x)
        [samples] = draw_posterior(self.sample_flat, [x], [y], [np.array([1, 2, 1])])
        assert np.all(samples > 0)
        # Integrate out both end states analytically; conditional end shapes are 3 and 2.
        density = (
            lambda middle: middle**3 * np.exp(-middle) / ((2 + middle) ** 3 * (1 + middle) ** 2)
        )
        mass = integrate.quad(density, 0, np.inf)[0]
        conditional_means = [lambda v: 3 / (2 + v), lambda v: v, lambda v: 2 / (1 + v)]
        means = np.array(
            [
                integrate.quad(lambda v: f(v) * density(v), 0, np.inf)[0] / mass
                for f in conditional_means
            ]
        )
        seconds = np.empty((3, 3))
        for i in range(3):
            for j in range(3):

                def conditional_second(v):
                    if i == j == 0:
                        return 12 / (2 + v) ** 2
                    if i == j == 2:
                        return 6 / (1 + v) ** 2
                    return conditional_means[i](v) * conditional_means[j](v)

                seconds[i, j] = (
                    integrate.quad(lambda v: conditional_second(v) * density(v), 0, np.inf)[0]
                    / mass
                )
        check_moments(samples, means, seconds - np.outer(means, means))

    # Predictions: joint checks expose incorrect reuse or independent resampling of parents.

    def test_posterior_predictive_normal(self):
        x = pi.normal(-0.2, 1.1)
        y = pi.normal(x, 0.7)
        first, second = pi.normal(x, 0.8), pi.normal(2 * x + 0.3, 0.6)
        xs, firsts, seconds, observed = draw_posterior(
            self.sample_flat, [x, first, second, y], [y], [0.9]
        )
        variance = 1 / (1 / 1.1**2 + 1 / 0.7**2)
        mean = variance * (-0.2 / 1.1**2 + 0.9 / 0.7**2)
        loading = np.array([1.0, 1.0, 2.0])
        covariance = variance * np.outer(loading, loading) + np.diag([0, 0.8**2, 0.6**2])
        check_moments(
            np.column_stack([xs, firsts, seconds]),
            np.array([mean, mean, 2 * mean + 0.3]),
            covariance,
        )
        np.testing.assert_allclose(observed, 0.9, atol=1e-7)

    def test_posterior_predictive_beta_bernoulli(self):
        p = pi.beta(1.0, 1.0)
        y = pi.bernoulli(p)
        first, second = pi.bernoulli(p), pi.bernoulli(p)
        ps, firsts, seconds = draw_posterior(self.sample_flat, [p, first, second], [y], [1])
        a, b = 2.0, 1.0
        mean, variance = a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))
        covariance = np.full((3, 3), variance)
        covariance[1, 1] = covariance[2, 2] = mean * (1 - mean)
        check_moments(np.column_stack([ps, firsts, seconds]), np.full(3, mean), covariance)
        assert np.all(np.isin(firsts, [0, 1])) and np.all(np.isin(seconds, [0, 1]))
        np.testing.assert_allclose(
            np.mean((firsts == 1) & (seconds == 1)),
            a * (a + 1) / ((a + b) * (a + b + 1)),
            atol=0.035,
        )

    def test_posterior_predictive_gamma_poisson(self):
        rate = pi.gamma(3.0, 2.0)
        y = pi.poisson(rate)
        first, second = pi.poisson(rate), pi.poisson(1.5 * rate)
        rates, firsts, seconds = draw_posterior(self.sample_flat, [rate, first, second], [y], [4])
        a, b = 7.0, 3.0
        mean, variance = a / b, a / b**2
        loading = np.array([1.0, 1.0, 1.5])
        covariance = variance * np.outer(loading, loading) + np.diag([0, mean, 1.5 * mean])
        check_moments(np.column_stack([rates, firsts, seconds]), mean * loading, covariance)
        np.testing.assert_allclose(np.mean(firsts == 0), (b / (b + 1)) ** a, atol=0.025)
        assert np.all(firsts >= 0) and np.all(firsts == np.floor(firsts))

    def test_posterior_predictive_dirichlet_categorical(self):
        p = pi.dirichlet(np.ones(3))
        y = pi.categorical(p)
        first, second = pi.categorical(p), pi.categorical(p)
        ps, firsts, seconds = draw_posterior(self.sample_flat, [p, first, second], [y], [1])
        alpha = np.array([1.0, 2.0, 1.0])
        total = alpha.sum()
        mean = alpha / total
        joint = (np.outer(alpha, alpha) + np.diag(alpha)) / (total * (total + 1))
        empirical = np.array(
            [[np.mean((firsts == i) & (seconds == j)) for j in range(3)] for i in range(3)]
        )
        np.testing.assert_allclose(empirical, joint, atol=0.025, rtol=0)
        np.testing.assert_allclose(ps.mean(0), mean, atol=0.025, rtol=0)
        assert np.all(np.isin(firsts, [0, 1, 2])) and np.all(np.isin(seconds, [0, 1, 2]))
