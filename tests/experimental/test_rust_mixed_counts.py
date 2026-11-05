"""Fixed-count validation and joint count-vector proposals in mixed Rust inference."""

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("_pangolin_rust")
from pangolin import interface as pi
from pangolin.experimental import rust_mixed as mixed
from pangolin.experimental._rust_lowering import prepare
from pangolin.testing.inference.posterior_tests import check_scalar


def count_distribution(family, n):
    if family == "binomial":
        return pi.binomial(n, 0.4)
    if family == "beta_binomial":
        return pi.beta_binomial(n, 1.7, 2.3)
    return pi.multinomial(n, [0.2, 0.5, 0.3])


@pytest.mark.parametrize("family", ["binomial", "beta_binomial", "multinomial"])
@pytest.mark.parametrize("wrapper", ["primitive", "composite", "vmap", "scan"])
def test_unobserved_random_count_is_rejected(family, wrapper):
    if wrapper == "scan":
        start = pi.constant([1, 1, 0] if family == "multinomial" else 2)
        rv = pi.scan(
            lambda previous: count_distribution(
                family, previous[0] + 1 if family == "multinomial" else previous + 1
            ),
            3,
        )(start)
    else:
        n = pi.binomial(np.array([3, 4]) if wrapper == "vmap" else 4, 0.5)
        if wrapper == "primitive":
            rv = count_distribution(family, n)
        elif wrapper == "composite":
            rv = pi.composite(lambda n: count_distribution(family, n + 1))(n)
        else:
            rv = pi.vmap(lambda n: count_distribution(family, n))(n)
    with pytest.raises(ValueError, match="unobserved random.*N must be fixed"):
        mixed.sample_flat([rv], [], [], deferred=False)


@pytest.mark.parametrize("family", ["binomial", "beta_binomial", "multinomial"])
def test_count_fixed_by_observation_cuts_its_random_ancestors(family):
    rate = pi.gamma(2, 1)
    n = pi.poisson(rate)
    z = count_distribution(family, n + 1)
    y = pi.normal(z, 0.9)
    value = np.full(z.shape, 1.1)
    zs, rates = mixed.sample_flat([z, rate], [n, y], [3, value], num_samples=10000, seed=97)
    zs, rates = zs[1000:].reshape(9000, -1), rates[1000:]
    if family == "multinomial":
        states = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)])
        weights = stats.multinomial.pmf(states, 4, [0.2, 0.5, 0.3])
    else:
        states = np.arange(5)[:, None]
        weights = (
            stats.binom.pmf(states[:, 0], 4, 0.4)
            if family == "binomial"
            else stats.betabinom.pmf(states[:, 0], 4, 1.7, 2.3)
        )
    weights *= stats.norm.pdf(value, states, 0.9).prod(1)
    weights /= weights.sum()
    actual = np.mean(np.all(zs[:, None, :] == states, axis=2), axis=0)
    np.testing.assert_allclose(actual, weights, atol=0.035, rtol=0)
    check_scalar(rates, stats.gamma(5, scale=0.5))


@pytest.mark.parametrize("family", ["binomial", "beta_binomial", "multinomial"])
def test_deferred_prediction_allows_random_count(family):
    n = pi.binomial(4, 0.5)
    z = count_distribution(family, n)
    y = pi.normal(n, 0.9)
    ns, zs = mixed.sample_flat([n, z], [y], [1.3], num_samples=10000, seed=99)
    samples = np.column_stack([ns[1000:], zs[1000:].reshape(9000, -1)])
    states, weights = [], []
    for total in range(5):
        values = (
            np.array(
                [(i, j, total - i - j) for i in range(total + 1) for j in range(total + 1 - i)]
            )
            if family == "multinomial"
            else np.arange(total + 1)[:, None]
        )
        if family == "multinomial":
            conditional = stats.multinomial.pmf(values, total, [0.2, 0.5, 0.3])
        elif family == "binomial":
            conditional = stats.binom.pmf(values[:, 0], total, 0.4)
        else:
            conditional = stats.betabinom.pmf(values[:, 0], total, 1.7, 2.3)
        states.extend(np.column_stack([np.full(len(values), total), values]))
        weights.extend(
            conditional * stats.binom.pmf(total, 4, 0.5) * stats.norm.pdf(1.3, total, 0.9)
        )
    weights = np.asarray(weights) / np.sum(weights)
    actual = np.mean(np.all(samples[:, None, :] == np.asarray(states), axis=2), axis=0)
    np.testing.assert_allclose(actual, weights, atol=0.035, rtol=0)


def test_multinomial_batch_counts_fixed_by_observed_array():
    n = pi.poisson(np.array([2.0, 3.0]))
    z = pi.vmap(lambda n: pi.multinomial(n, [0.2, 0.5, 0.3]))(n)
    y = pi.normal(z, 0.9)
    values = np.array([[0.1, 0.7, 0.2], [0.8, 2.1, 0.9]])
    [samples] = mixed.sample_flat(
        [z], [n, y], [np.array([1, 4]), values], num_samples=10000, seed=101
    )
    samples = samples[1000:]
    for batch, total in enumerate([1, 4]):
        states = np.array(
            [(i, j, total - i - j) for i in range(total + 1) for j in range(total + 1 - i)]
        )
        weights = stats.multinomial.pmf(states, total, [0.2, 0.5, 0.3])
        weights *= stats.norm.pdf(values[batch], states, 0.9).prod(1)
        weights /= weights.sum()
        actual = np.mean(np.all(samples[:, batch, None, :] == states, axis=2), axis=0)
        np.testing.assert_allclose(actual, weights, atol=0.035, rtol=0)


@pytest.mark.parametrize("wrapper", ["nested_vmap", "vmap_scan", "scan_vmap"])
def test_multinomial_groups_through_nested_wrappers(wrapper):
    probabilities = np.array([[0.3, 0.7], [0.6, 0.4]])
    p = pi.constant(probabilities)
    if wrapper == "nested_vmap":
        z = pi.vmap(lambda p: pi.vmap(lambda q: pi.multinomial(2, q))(p))(
            pi.constant(np.broadcast_to(probabilities, (2, 2, 2)))
        )
    elif wrapper == "vmap_scan":
        z = pi.vmap(
            lambda p: pi.scan(lambda previous: pi.multinomial(2, (previous + p) / 3), 2)(
                pi.constant([1, 1])
            )
        )(p)
    else:
        z = pi.scan(
            lambda previous: pi.vmap(lambda x, q: pi.multinomial(2, (x + q) / 3))(previous, p), 2
        )(pi.constant(np.array([[1, 1], [1, 1]])))
    y = pi.normal(z, 0.9)
    [samples] = mixed.sample_flat([z], [y], [np.ones(z.shape)], num_samples=1000, seed=103)
    assert samples.shape == (1000, 2, 2, 2)
    assert np.all(samples >= 0) and np.all(samples == np.floor(samples))
    np.testing.assert_array_equal(samples.sum(-1), np.full((1000, 2, 2), 2))
    np.testing.assert_array_equal(mixed.fixed_discrete_support_size(z), np.full(z.shape, 3))


@pytest.mark.parametrize("n, p", [(0, [0.2, 0.8]), (3, [1.0]), (3, [0.0, 1.0, 0.0])])
def test_multinomial_singleton_states(n, p):
    z = pi.multinomial(n, p)
    [samples] = mixed.sample_flat([z], [], [], deferred=False, num_samples=100, seed=107)
    expected = np.zeros(len(p), dtype=int)
    expected[np.argmax(p)] = n
    np.testing.assert_array_equal(samples, np.broadcast_to(expected, (100, len(p))))


def test_native_multinomial_transition_matrix_and_cached_density():
    z = pi.multinomial(2, [0.3, 0.7])
    program, _, _ = prepare([z])
    result = program.sample_mixed_hmc([[0.0, 2.0]], 0, [3, 3], 60000, 0.1, 109, [2])
    samples = np.asarray(result[0])[:, 0].astype(int)
    previous = np.r_[0, samples[:-1]]
    target = stats.binom.pmf(np.arange(3), 2, 0.3)
    transition = np.zeros((3, 3))
    for old in range(3):
        for delta in range(-2, 3):
            proposal = 0.1 + (0.25 if abs(delta) == 1 else 0)
            new = old + delta
            if 0 <= new <= 2:
                transition[old, new] += proposal * min(1, target[new] / target[old])
        transition[old, old] += 1 - transition[old].sum()
    # A sweep makes two random-pair attempts for this two-category vector.
    empirical = np.array(
        [[np.mean(samples[previous == old] == new) for new in range(3)] for old in range(3)]
    )
    np.testing.assert_allclose(empirical, transition @ transition, atol=0.025, rtol=0)
    assert np.any(np.asarray(result[5]) == 2)
    assert np.all(np.asarray(result[5]) <= 2)
    np.testing.assert_array_equal(np.asarray(result[0]).sum(1), np.full(60000, 2))


def test_native_multinomial_metadata_validation():
    z = pi.multinomial(3, [0.2, 0.5, 0.3])
    program, _, _ = prepare([z])
    for sizes, categories in [
        ([4, 4, 4], []),
        ([4, 4, 4], [2]),
        ([4, 4, 5], [3]),
        ([5, 5, 5], [3]),
        ([4], [3]),
    ]:
        with pytest.raises(ValueError):
            program.sample_mixed_hmc([[1.0, 1.0, 1.0]], 0, sizes, 10, 0.1, 113, categories)
