"""Backend-independent Scan tests, using the flat callbacks in BackendTestBase.

References explicitly evaluate recurrences and conditional densities. Sampling
checks use independent innovations, fixed sample counts, and conservative
statistical tolerances; no particular random-key splitting scheme is required.
"""

import itertools

import numpy as np
import pytest
from scipy import stats

from pangolin import ir
from .base import BackendTestBase

DRAWS = 8192


def constant(value):
    return ir.RV(ir.Constant(value))


def check_innovations(values):
    values = np.asarray(values).reshape(DRAWS, -1)
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values.mean(axis=0), 0, atol=0.08, rtol=0)
    np.testing.assert_allclose(
        np.cov(values, rowvar=False), np.eye(values.shape[1]), atol=0.12, rtol=0
    )


class ScanTests(BackendTestBase):
    """Evaluate, sample, and score recurrences without backend-specific helpers."""

    def check_scan_value(self, rv, expected):
        [actual] = self.ancestor_sample_flat([rv])
        assert np.asarray(actual).shape == rv.shape == np.asarray(expected).shape
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)

    def check_scan_log_prob(self, rv, value, expected):
        actual = np.asarray(self.ancestor_log_prob_flat([rv], [self.cast(value)]))
        assert actual.shape == ()
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)

    @pytest.mark.parametrize("length", [1, 5])
    @pytest.mark.parametrize("mapped", [False, True])
    def test_scan_scalar_recurrence(self, length, mapped):
        increments = np.linspace(0.3, 1.4, length) if mapped else 0.6
        rv = ir.RV(
            ir.Scan(ir.Add(), length, (0 if mapped else None,)), constant(2.3), constant(increments)
        )
        self.check_scan_value(rv, 2.3 + np.cumsum(np.broadcast_to(increments, (length,))))

    def test_scan_no_noncarry_inputs(self):
        negate = ir.Composite(1, [ir.Constant(-1.0), ir.Mul()], [[], [0, 1]])
        rv = ir.RV(ir.Scan(negate, 4, ()), constant(2.3))
        self.check_scan_value(rv, [-2.3, 2.3, -2.3, 2.3])

    @pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
    def test_scan_matrix_carry_and_arbitrary_input_axis(self, axis):
        start = np.arange(6).reshape(2, 3) / 10
        increments = np.arange(24).reshape(4, 2, 3) / 20
        mapped = ir.VMap(ir.VMap(ir.Add(), (0, 0)), (0, 0))
        rv = ir.RV(
            ir.Scan(mapped, 4, (axis,)), constant(start), constant(np.moveaxis(increments, 0, axis))
        )
        self.check_scan_value(rv, start + np.cumsum(increments, axis=0))

    @pytest.mark.parametrize("mapped", [False, True])
    def test_scan_vector_matrix_multiplication(self, mapped):
        start = np.array([1.2, -0.7])
        matrices = np.array(
            [[[0.7, 0.2], [-0.1, 0.8]], [[0.8, -0.3], [0.2, 0.6]], [[0.5, 0.1], [0.3, 0.7]]]
        )
        inputs = np.moveaxis(matrices, 0, 1) if mapped else matrices[0]
        rv = ir.RV(
            ir.Scan(ir.Matmul(), 3, (1 if mapped else None,)), constant(start), constant(inputs)
        )
        expected, carry = [], start
        for matrix in matrices if mapped else [matrices[0]] * 3:
            carry = carry @ matrix
            expected.append(carry)
        self.check_scan_value(rv, expected)

    @pytest.mark.parametrize("length", [1, 4])
    @pytest.mark.parametrize("mapped", [False, True])
    def test_scan_normal_random_walk(self, length, mapped):
        scale = np.linspace(0.5, 1.4, length) if mapped else 0.8
        rv = ir.RV(
            ir.Scan(ir.Normal(), length, (0 if mapped else None,)), constant(1.3), constant(scale)
        )
        value = np.linspace(-0.2, 1.1, length)
        means = np.concatenate(([1.3], value[:-1]))
        self.check_scan_log_prob(rv, value, stats.norm.logpdf(value, means, scale).sum())
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, length)
        previous = np.concatenate((np.full((DRAWS, 1), 1.3), draws[:, :-1]), axis=1)
        check_innovations((draws - previous) / scale)

    @pytest.mark.parametrize("scan_outside", [False, True])
    def test_scan_composite_autoregression(self, scan_outside):
        # x[t] ~ Normal(0.6*x[t-1] + drift[t], exp(log_scale)).
        step = ir.Composite(
            3,
            [ir.Constant(0.6), ir.Mul(), ir.Add(), ir.Exp(), ir.Normal()],
            [[], [0, 3], [4, 1], [2], [5, 6]],
        )
        scan = ir.Scan(step, 4, (0, None))
        op = scan if scan_outside else ir.Composite(3, [scan], [[0, 1, 2]])
        drift, scale = np.array([0.2, -0.4, 0.7, 0.1]), 0.8
        rv = ir.RV(op, constant(1.3), constant(drift), constant(np.log(scale)))
        value = np.array([0.4, -0.2, 0.8, 0.6])
        means = 0.6 * np.r_[1.3, value[:-1]] + drift
        self.check_scan_log_prob(rv, value, stats.norm.logpdf(value, means, scale).sum())
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 4)
        previous = np.concatenate((np.full((DRAWS, 1), 1.3), draws[:, :-1]), axis=1)
        check_innovations((draws - 0.6 * previous - drift) / scale)

    @pytest.mark.parametrize("map_outside", [False, True])
    def test_scan_vmap_random_walks(self, map_outside):
        start = np.array([1.2, -0.4])
        scales = np.array([[0.5, 0.8, 1.1], [1.3, 0.7, 0.4]])
        values = np.array([[0.3, -0.2, 0.8], [-0.5, 0.4, 0.9]])
        if map_outside:
            op = ir.VMap(ir.Scan(ir.Normal(), 3, (0,)), (0, 0))
            expected_values = values
        else:
            op = ir.Scan(ir.VMap(ir.Normal(), (0, 0)), 3, (1,))
            expected_values = values.T
        rv = ir.RV(op, constant(start), constant(scales))
        means = np.concatenate((start[:, None], values[:, :-1]), axis=1)
        self.check_scan_log_prob(
            rv, expected_values, stats.norm.logpdf(values, means, scales).sum()
        )
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, *rv.shape)
        if not map_outside:
            draws = draws.transpose(0, 2, 1)
        previous = np.concatenate(
            (np.broadcast_to(start[None, :, None], (DRAWS, 2, 1)), draws[:, :, :-1]), axis=2
        )
        check_innovations((draws - previous) / scales)

    @pytest.mark.parametrize("mapped", [False, True])
    def test_scan_multivariate_normal(self, mapped):
        if ir.MultiNormal in self._ops_without_sampling_support:
            pytest.skip("MultiNormal sampling is unsupported")
        start = np.array([1.2, -0.3])
        covariances = np.array(
            [[[1.2, 0.3], [0.3, 0.8]], [[0.7, -0.2], [-0.2, 1.5]], [[1.8, 0.4], [0.4, 1.1]]]
        )
        if not mapped:
            covariances[:] = covariances[0]
        parent = np.moveaxis(covariances, 0, 2) if mapped else covariances[0]
        rv = ir.RV(
            ir.Scan(ir.MultiNormal(), 3, (2 if mapped else None,)),
            constant(start),
            constant(parent),
        )
        value = np.array([[0.4, -0.2], [0.7, 1.1], [-0.3, 0.8]])
        means = np.concatenate((start[None], value[:-1]))
        expected = sum(
            stats.multivariate_normal.logpdf(v, m, c)
            for v, m, c in zip(value, means, covariances, strict=True)
        )
        self.check_scan_log_prob(rv, value, expected)
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 3, 2)
        previous = np.concatenate((np.broadcast_to(start, (DRAWS, 1, 2)), draws[:, :-1]), axis=1)
        residuals = draws - previous
        whitened = [
            np.linalg.solve(np.linalg.cholesky(c), residuals[:, t].T).T
            for t, c in enumerate(covariances)
        ]
        check_innovations(np.stack(whitened, axis=1))

    def test_scan_random_initial_state_is_shared_and_counted_once(self):
        start = ir.RV(ir.Normal(), constant(0.3), constant(1.2))
        op = ir.Scan(ir.Normal(), 3, (None,))
        x, y = ir.RV(op, start, constant(0.7)), ir.RV(op, start, constant(0.7))
        a, b, initial = np.array([0.1, -0.2, 0.4]), np.array([0.8, 0.3, 0.7]), 0.5
        actual = self.ancestor_log_prob_flat([y, start, x], list(map(self.cast, [b, initial, a])))
        expected = stats.norm.logpdf(initial, 0.3, 1.2)
        for values in [a, b]:
            expected += stats.norm.logpdf(values, np.r_[initial, values[:-1]], 0.7).sum()
        assert np.asarray(actual).shape == ()
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        ys, starts, xs = map(np.asarray, self.ancestor_sample_flat([y, start, x], size=DRAWS))
        innovations = [((starts - 0.3) / 1.2)[:, None]]
        for draws in [xs, ys]:
            previous = np.concatenate((starts[:, None], draws[:, :-1]), axis=1)
            innovations.append((draws - previous) / 0.7)
        check_innovations(np.concatenate(innovations, axis=1))

    def test_scan_bernoulli_markov_chain(self):
        # P(x[t]=1 | x[t-1]) = 0.2 + 0.6*x[t-1].
        step = ir.Composite(
            1,
            [ir.Constant(0.6), ir.Mul(), ir.Constant(0.2), ir.Add(), ir.Bernoulli()],
            [[], [0, 1], [], [2, 3], [4]],
        )
        rv = ir.RV(ir.Scan(step, 4, ()), constant(0))
        paths = np.array(list(itertools.product([0, 1], repeat=4)))
        probabilities = []
        for path in paths:
            p = 0.2 + 0.6 * np.r_[0, path[:-1]]
            expected = stats.bernoulli.logpmf(path, p).sum()
            self.check_scan_log_prob(rv, path, expected)
            probabilities.append(np.exp(expected))
        np.testing.assert_allclose(np.sum(probabilities), 1)
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 4)
        assert np.all((draws == 0) | (draws == 1))
        frequencies = [np.all(draws == path, axis=1).mean() for path in paths]
        np.testing.assert_allclose(frequencies, probabilities, atol=0.025, rtol=0)

    def test_scan_nested_random_recurrences(self):
        # Each outer step starts an inner walk from entry 0 of the previous row.
        inner = ir.Scan(ir.Normal(), 3, (None,))
        step = ir.Composite(3, [ir.Index(), inner], [[0, 1], [3, 2]])
        rv = ir.RV(
            ir.Scan(step, 2, (None, None)), constant([1.2, -0.4, 0.7]), constant(0), constant(0.8)
        )
        value = np.array([[0.3, 0.8, -0.2], [0.4, -0.1, 0.9]])
        means = np.array([[1.2, 0.3, 0.8], [0.3, 0.4, -0.1]])
        self.check_scan_log_prob(rv, value, stats.norm.logpdf(value, means, 0.8).sum())
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 2, 3)
        means = np.empty_like(draws)
        means[:, 0, 0] = 1.2
        means[:, 1, 0] = draws[:, 0, 0]
        means[:, :, 1:] = draws[:, :, :-1]
        check_innovations((draws - means) / 0.8)

    def test_scan_identity_preserves_random_capture(self):
        start = ir.RV(ir.Normal(), constant(0.3), constant(1.2))
        rv = ir.RV(ir.Scan(ir.Identity(), 4, ()), start)
        starts, paths = map(np.asarray, self.ancestor_sample_flat([start, rv], size=7))
        assert paths.shape == (7, 4)
        np.testing.assert_array_equal(paths, np.repeat(starts[:, None], 4, axis=1))

    def test_scan_log_prob_as_deterministic_rv(self):
        values, scales = np.array([0.5, -0.3, 0.8]), np.array([0.6, 1.2, 0.8])
        op = ir.Scan(ir.Normal(), 3, (0,))
        rv = ir.RV(ir.LogProb(op), constant(values), constant(1.3), constant(scales))
        expected = stats.norm.logpdf(values, np.r_[1.3, values[:-1]], scales).sum()
        self.check_scan_value(rv, expected)

    def test_scan_step_can_ignore_carry(self):
        step = ir.Composite(2, [ir.Constant(0.3), ir.Normal()], [[], [2, 1]])
        rv = ir.RV(ir.Scan(step, 4, (None,)), constant(9.0), constant(0.8))
        values = np.array([0.5, -0.3, 0.8, 1.2])
        self.check_scan_log_prob(rv, values, stats.norm.logpdf(values, 0.3, 0.8).sum())
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        assert np.asarray(draws).shape == (DRAWS, 4)
        check_innovations((np.asarray(draws) - 0.3) / 0.8)

    def test_scan_bijected_steps(self):
        # log(x[t]) = log(x[t-1]) + Normal(0, scale[t]).
        bijector = ir.Bijector(ir.Exp(), ir.Log(), ir.Composite(2, [ir.Identity()], [[0]]))
        step = ir.Composite(2, [ir.Log(), ir.Bijected(ir.Normal(), bijector)], [[0], [2, 1]])
        scales = np.array([0.4, 0.7, 0.5])
        rv = ir.RV(ir.Scan(step, 3, (0,)), constant(1.3), constant(scales))
        values = np.array([0.8, 1.4, 0.9])
        means = np.log(np.r_[1.3, values[:-1]])
        expected = (stats.norm.logpdf(np.log(values), means, scales) - np.log(values)).sum()
        self.check_scan_log_prob(rv, values, expected)
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 3)
        assert np.all(draws > 0)
        previous = np.concatenate((np.full((DRAWS, 1), 1.3), draws[:, :-1]), axis=1)
        check_innovations((np.log(draws) - np.log(previous)) / scales)
