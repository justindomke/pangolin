"""Numerical, stationary-distribution, and API checks for the Rust HMC prototype."""
from collections import namedtuple

import numpy as np
import pytest

pytest.importorskip('_pangolin_rust')
from pangolin import interface as pi
from pangolin.experimental import rust_backend as rust


def test_normal_posterior_and_expected_work_by_trajectory_length():
    z = pi.normal(0, 1)
    y = pi.normal(z, 1)
    draws, info = rust.sample_hmc(z, 0.0, y, 1.0, num_samples=40000, step_size=0.3, seed=7)
    assert draws.shape == (40000,)
    assert abs(draws.mean() - 0.5) < 0.025
    assert abs(draws.var() - 0.5) < 0.025
    assert info['accepted'].mean() > 0.95
    np.testing.assert_array_equal(info['num_gradient_evaluations'], info['num_integration_steps'])
    counts = np.array([(info['num_integration_steps'] == n).sum() for n in (5,25,125)])
    np.testing.assert_allclose(counts / counts.sum(), np.array([25,5,1])/31, atol=0.007)
    work = counts * [5,25,125]
    np.testing.assert_allclose(work / work.sum(), [1/3]*3, atol=0.025)
    assert np.all((info['acceptance_probability'] >= 0) & (info['acceptance_probability'] <= 1))


def test_correlated_posterior_pytrees_and_seed_reproducibility():
    Pair = namedtuple('Pair', 'first second')
    z = pi.normal(0, 1)
    w = pi.normal(z, 0.7)
    y = pi.normal(w, 0.5)
    variables = {'latents': Pair(z, [w]), 'empty': ()}
    initial = {'latents': Pair(0.0, [0.0]), 'empty': ()}
    observations = {'data': y}
    values = {'data': 1.2}
    draws, info = rust.sample_hmc(variables, initial, observations, values,
                                  num_samples=40000, step_size=0.18, seed=27)
    assert isinstance(draws['latents'], Pair)
    assert draws['empty'] == ()
    matrix = np.column_stack([draws['latents'].first, draws['latents'].second[0]])
    prior = np.array([[1.,1.],[1.,1.49]])
    expected_mean = prior[:,1] * 1.2/1.74
    expected_cov = prior - np.outer(prior[:,1],prior[:,1])/1.74
    np.testing.assert_allclose(matrix.mean(axis=0), expected_mean, atol=0.025)
    np.testing.assert_allclose(np.cov(matrix.T), expected_cov, atol=0.025)
    repeated, repeated_info = rust.sample_hmc(variables, initial, observations, values,
                                             num_samples=50, step_size=0.18, seed=27)
    np.testing.assert_array_equal(repeated['latents'].first, matrix[:50,0])
    for key in info:
        np.testing.assert_array_equal(repeated_info[key], info[key][:50])
    different, _ = rust.sample_hmc(variables, initial, observations, values,
                                   num_samples=50, step_size=0.18, seed=28)
    assert not np.array_equal(different['latents'].first, matrix[:50,0])


def test_acceptance_matches_exact_harmonic_leapfrog_matrix():
    # For a standard normal, leapfrog is a known 2x2 linear map of (q,p).
    # Recover the sampled momentum from each accepted q -> q' transition and
    # independently verify the reported Metropolis probability.
    epsilon = 0.9
    draws, info = rust.sample_hmc(pi.normal(0,1), 0.7,
                                 num_samples=3000, step_size=epsilon, seed=42)
    step = np.array([[1-epsilon**2/2, epsilon],
                     [-epsilon*(1-epsilon**2/4), 1-epsilon**2/2]])
    q = 0.7
    checked = 0
    for new_q, accepted, probability, length in zip(draws, info['accepted'],
            info['acceptance_probability'], info['num_integration_steps']):
        if accepted:
            matrix = np.linalg.matrix_power(step, int(length))
            p = (new_q - matrix[0,0]*q) / matrix[0,1]
            new_p = matrix[1,0]*q + matrix[1,1]*p
            log_ratio = 0.5*(q*q+p*p-new_q*new_q-new_p*new_p)
            assert probability == pytest.approx(np.exp(min(0.,log_ratio)), abs=2e-11)
            checked += 1
        else:
            assert new_q == q
        q = new_q
    assert checked > 2000
    assert (~info['accepted']).sum() > 20


def test_invalid_trajectories_reject_and_recover_without_corrupting_state():
    z = pi.normal(0, 1)
    y = pi.normal(0, pi.exp(z))
    draws, info = rust.sample_hmc(z, 0.0, y, 0.7,
                                 num_samples=3000, step_size=1.2, seed=19)
    assert np.isfinite(draws).all()
    assert np.any(info['accepted'])
    assert np.any(info['acceptance_probability'] == 0)
    assert np.any(info['num_gradient_evaluations'] < info['num_integration_steps'])
    assert np.all(info['num_gradient_evaluations'] <= info['num_integration_steps'])
    previous = np.r_[0., draws[:-1]]
    np.testing.assert_array_equal(draws[~info['accepted']], previous[~info['accepted']])
    # Every retained state still has a valid joint density and gradient.
    evaluate = rust.ancestor_value_and_grad([z,y])
    for value in draws[::20]:
        logp, gradient = evaluate([value,0.7])
        assert np.isfinite(logp) and np.isfinite(gradient).all()
    frozen, info = rust.sample_hmc(z, 0.0, y, 0.7,
                                   num_samples=10, step_size=1e200, seed=19)
    np.testing.assert_array_equal(frozen, np.zeros(10))
    assert not info['accepted'].any()
    np.testing.assert_array_equal(info['acceptance_probability'], np.zeros(10))


def test_no_warmup_zero_draws_and_validation():
    z = pi.normal(0, 1)
    y = pi.normal(z, 1)
    draws, info = rust.sample_hmc([z], [0.0], num_samples=0)
    assert draws[0].shape == (0,)
    assert all(a.shape == (0,) for a in info.values())
    one, one_info = rust.sample_hmc(z, 0.0, num_samples=1, seed=3)
    assert one.shape == (1,) and one_info['accepted'].shape == (1,)
    assert one[0] != 0.0
    for step_size in (0., -1., np.inf, np.nan):
        with pytest.raises(ValueError, match='step_size'):
            rust.sample_hmc(z, 0.0, step_size=step_size)
    for initial in (np.nan, np.inf):
        with pytest.raises(ValueError, match='finite'):
            rust.sample_hmc(z, initial)
    with pytest.raises(ValueError, match='latent'):
        rust.sample_hmc([], [])
    with pytest.raises(ValueError, match='distinct'):
        rust.sample_hmc(z, 0., z, 1.)
    with pytest.raises(ValueError, match='upstream'):
        rust.sample_hmc(y, 0.)
    with pytest.raises(ValueError, match='structure'):
        rust.sample_hmc([z], 0.)
    with pytest.raises(ValueError, match='scalar'):
        rust.sample_hmc(z, np.array([1.,2.]))
    with pytest.raises(OverflowError):
        rust.sample_hmc(z, 0., num_samples=-1)
    with pytest.raises(OverflowError):
        rust.sample_hmc(z, 0., seed=-1)
    # Finite inputs can still give a non-finite initial target or gradient.
    with pytest.raises(ValueError, match='finite'):
        rust.sample_hmc(z, 1e200)
