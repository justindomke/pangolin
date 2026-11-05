"""Poisson scale proposals checked against transition probabilities and posteriors."""

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("_pangolin_rust")
from pangolin import interface as pi
from pangolin.experimental import rust_mixed as mixed
from pangolin.experimental._rust_lowering import prepare
from pangolin.testing.inference.posterior_tests import check_moments


def test_native_poisson_transition_probabilities():
    z = pi.poisson(4)
    y = pi.normal(z, 2)
    program, _, _ = prepare([z, y], fixed={y: [4.0]})
    result = program.sample_mixed_hmc([[4.0]], 0, [None], 100000, 0.1, 127)
    samples = np.asarray(result[0])[:, 0].astype(int)
    previous = np.r_[4, samples[:-1]]
    states = np.arange(21)
    target = stats.poisson.pmf(states, 4) * stats.norm.pdf(4, states, 2)
    transition = np.zeros((21, 21))
    for old in states:
        for new in states:
            if old == new:
                continue
            proposal = 0.25 if abs(new - old) == 1 else 0.0
            lower, upper = sorted([old, new])
            if lower > 0:
                # k must round lower*k to upper AND upper/k back to lower.
                left = max(1.0, (upper - 0.5) / lower, upper / (lower + 0.5))
                right = min(np.sqrt(2), (upper + 0.5) / lower, upper / (lower - 0.5))
                if left < right:
                    proposal += 0.25 * np.log(right / left) / np.log(np.sqrt(2))
            transition[old, new] = proposal * min(1.0, target[new] / target[old])
        transition[old, old] = 1 - transition[old].sum()
    empirical = np.array(
        [[np.mean(samples[previous == old] == new) for new in states] for old in range(2, 8)]
    )
    np.testing.assert_allclose(empirical, transition[2:8], atol=0.02, rtol=0)
    assert np.any(np.abs(samples - previous) > 1)
    np.testing.assert_array_equal(result[5], samples != previous)


@pytest.mark.parametrize("wrapper", ["composite", "nested_vmap"])
def test_wrapped_poisson_posteriors(wrapper):
    rates = np.array([[0.3, 4.0], [15.0, 80.0]])
    if wrapper == "composite":
        z = pi.composite(lambda x: pi.poisson(pi.exp(x)))(pi.constant(np.log(rates)))
    else:
        z = pi.vmap(pi.vmap(pi.poisson))(pi.constant(rates))
    y = pi.normal(z, 1.5)
    values = np.array([[0.1, 2.3], [13.0, 87.0]])
    [samples] = mixed.sample_flat([z], [y], [values], num_samples=21000, seed=131)
    samples = samples[1000:]
    assert samples.shape == (20000, 2, 2)
    assert np.issubdtype(samples.dtype, np.integer) and np.all(samples >= 0)
    means, variances = [], []
    for i, j in np.ndindex(rates.shape):
        states = np.arange(int(stats.poisson.ppf(1 - 1e-12, rates[i, j])) + 1)
        weights = stats.poisson.pmf(states, rates[i, j]) * stats.norm.pdf(values[i, j], states, 1.5)
        weights /= weights.sum()
        np.testing.assert_allclose(
            np.mean(samples[:, i, j, None] == states, axis=0), weights, atol=0.035, rtol=0
        )
        mean = weights @ states
        means.append(mean)
        variances.append(weights @ (states - mean) ** 2)
    check_moments(samples.reshape(len(samples), 4), means, np.diag(variances))


def test_poisson_prior_zero_draws_and_validation():
    z = pi.poisson(7)
    [samples] = mixed.sample_flat([z], [], [], deferred=False, num_samples=21000, seed=137)
    check_moments(samples[1000:], 7, 7)
    [empty] = mixed.sample_flat([z], [], [], deferred=False, num_samples=0)
    assert empty.shape == (0,) and empty.dtype == np.int64
    program, _, _ = prepare([z])
    for initial in [-1.0, 0.5, float(2**53)]:
        with pytest.raises(ValueError):
            program.sample_mixed_hmc([[initial]], 0, [None], 1, 0.1, 139)
