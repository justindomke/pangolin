"""Backend-independent VMap conformance tests.

Inherit ``VmapTests`` and supply the callbacks from ``BackendTestBase``. These
check observable values and distributions, never a backend's PRNG splitting
scheme. Random checks use fixed sample counts and conservative tolerances rather
than retrying until they pass. Gradient checks need a separate callback contract.
"""

import numpy as np
import pytest
from scipy import stats

from pangolin import ir
from .base import BackendTestBase

DRAWS = 8192


def constant(value):
    return ir.RV(ir.Constant(value))


def assert_independent_standardized(draws, covariance_atol=0.1):
    """Check zero means and identity covariance, including between mapped copies."""
    draws = np.asarray(draws).reshape(DRAWS, -1)
    assert np.isfinite(draws).all()
    np.testing.assert_allclose(draws.mean(axis=0), 0, atol=0.08, rtol=0)
    np.testing.assert_allclose(
        np.cov(draws, rowvar=False), np.eye(draws.shape[1]), atol=covariance_atol, rtol=0
    )


def multivariate_case(mapped_covariance):
    means = np.array([[0.2, 1.1, -0.7], [1.3, -0.4, 0.5]])
    covariances = np.array(
        [
            [[1.2, 0.3], [0.3, 0.8]],
            [[0.7, -0.2], [-0.2, 1.5]],
            [[1.8, 0.4], [0.4, 1.1]],
        ]
    )
    if mapped_covariance:
        # Covariance shape (event, map, event): the map axis is in the middle.
        covariance = constant(np.moveaxis(covariances, 0, 1))
        axes = (1, 1)
    else:
        covariance = constant(covariances[0])
        covariances = np.repeat(covariances[:1], 3, axis=0)
        axes = (1, None)
    rv = ir.RV(ir.VMap(ir.MultiNormal(), axes), constant(means), covariance)
    return rv, means.T, covariances


class VmapTests(BackendTestBase):
    """Evaluate, sample, and score mapped Ops using only the shared flat callbacks."""

    def check_value(self, rv, expected):
        [actual] = self.ancestor_sample_flat([rv])
        actual, expected = np.asarray(actual), np.asarray(expected)
        assert actual.shape == expected.shape == rv.shape
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)

    def check_log_prob(self, rv, value, expected):
        actual = np.asarray(self.ancestor_log_prob_flat([rv], [self.cast(value)]))
        assert actual.shape == ()  # One joint density, not one entry per mapped copy.
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)

    def check_normal_samples(self, rv, mean, scale):
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, *rv.shape)
        assert_independent_standardized((draws - mean) / scale)

    @pytest.mark.parametrize("axes", [(0, None), (None, 0), (0, 0)])
    @pytest.mark.parametrize("axis_size", [None, 3])
    def test_vmap_scalar_inputs(self, axes, axis_size):
        x = np.array([0.2, 1.1, -0.7]) if axes[0] is not None else np.array(1.3)
        y = np.array([1.4, -0.3, 0.8]) if axes[1] is not None else np.array(0.6)
        rv = ir.RV(ir.VMap(ir.Sub(), axes, axis_size), constant(x), constant(y))
        self.check_value(rv, x - y)

    @pytest.mark.parametrize("axis_size", [1, 4])
    def test_vmap_unmapped_inputs(self, axis_size):
        rv = ir.RV(ir.VMap(ir.Exp(), (None,), axis_size), constant(0.7))
        self.check_value(rv, np.full(axis_size, np.exp(0.7)))

    def test_vmap_no_inputs(self):
        rv = ir.RV(ir.VMap(ir.Constant([1.1, 2.2]), (), 3))
        self.check_value(rv, [[1.1, 2.2], [1.1, 2.2], [1.1, 2.2]])

    def test_vmap_index_paired(self):
        array = np.arange(6).reshape(2, 3) / 10 - 0.3
        rows, columns = np.array([1, 0, -1, -2]), np.array([2, -1, 0, 1])
        op = ir.VMap(ir.Index(), (None, 0, 0))
        output = ir.RV(op, constant(array), constant(rows), constant(columns))
        self.check_value(output, array[rows, columns])

    def test_vmap_index_nested(self):
        array = np.arange(6).reshape(2, 3) / 10 - 0.3
        rows, columns = np.array([1, 0, -1]), np.array([2, 0, -1, 1])
        op = ir.VMap(ir.VMap(ir.Index(), (None, None, 0)), (None, 0, None))
        output = ir.RV(op, constant(array), constant(rows), constant(columns))
        self.check_value(output, array[np.ix_(rows, columns)])

    @pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
    def test_vmap_output_axis_is_prepended(self, axis):
        x = np.arange(24).reshape(2, 3, 4) / 7
        rv = ir.RV(ir.VMap(ir.Identity(), (axis,)), constant(x))
        self.check_value(rv, np.moveaxis(x, axis, 0))

    @pytest.mark.parametrize("axes", [(1, None), (1, 1), (-1, 0)])
    def test_vmap_matrix_vector_product(self, axes):
        a = np.arange(24).reshape(3, 2, 4) / 7 - 1
        b = np.array([[0.2, -0.4, 1.1, 0.7], [1.3, 0.5, -0.2, 0.8], [-0.6, 1.2, 0.3, 0.9]])
        input_a = np.moveaxis(a, 0, axes[0])
        input_b = b[0] if axes[1] is None else np.moveaxis(b, 0, axes[1])
        rv = ir.RV(ir.VMap(ir.Matmul(), axes), constant(input_a), constant(input_b))
        expected = np.stack([a[i] @ (b[0] if axes[1] is None else b[i]) for i in range(3)])
        self.check_value(rv, expected)

    def test_vmap_nested_outer_product(self):
        x, y = np.array([0.2, 1.1, -0.7]), np.array([1.3, 0.6])
        op = ir.VMap(ir.VMap(ir.Sub(), (0, None)), (None, 0))
        self.check_value(ir.RV(op, constant(x), constant(y)), x[None, :] - y[:, None])

    def test_vmap_nested_axes_refer_to_sliced_inputs(self):
        a = np.arange(24).reshape(2, 3, 4) / 7 - 1
        weights = np.array([0.3, -0.5, 1.1, 0.7])
        op = ir.VMap(ir.VMap(ir.Matmul(), (0, None)), (1, None))
        expected = np.array([[a[i, j] @ weights for i in range(2)] for j in range(3)])
        self.check_value(ir.RV(op, constant(a), constant(weights)), expected)

    def test_vmap_three_nested_axes(self):
        a = np.arange(24).reshape(2, 3, 4) / 10
        op = ir.VMap(ir.VMap(ir.VMap(ir.Exp(), (0,)), (0,)), (0,))
        self.check_value(ir.RV(op, constant(a)), np.exp(a))

    def test_vmap_singleton_mapped_axis_is_preserved(self):
        x = np.arange(6).reshape(2, 1, 3)
        rv = ir.RV(ir.VMap(ir.Identity(), (1,)), constant(x))
        self.check_value(rv, x.transpose(1, 0, 2))

    def test_vmap_sample_axis_is_separate(self):
        value = np.arange(6).reshape(2, 3)
        rv = ir.RV(ir.VMap(ir.Identity(), (1,)), constant(value))
        for size in (1, 7):
            [draws] = self.ancestor_sample_flat([rv], size=size)
            draws = np.asarray(draws)
            assert draws.shape == (size, 3, 2)
            np.testing.assert_array_equal(draws, np.broadcast_to(value.T, (size, 3, 2)))

    def test_vmap_does_not_resample_captured_random_parent(self):
        x = ir.RV(ir.Normal(), constant(0.3), constant(1.2))
        copies = ir.RV(ir.VMap(ir.Identity(), (None,), 4), x)
        [draws, x_draws] = self.ancestor_sample_flat([copies, x], size=100)
        np.testing.assert_array_equal(
            np.asarray(draws), np.repeat(np.asarray(x_draws)[:, None], 4, axis=1)
        )

    @pytest.mark.parametrize("axes", [(None, None), (0, None), (None, 0), (0, 0)])
    def test_vmap_normal_sampling_and_log_prob(self, axes):
        mean = np.array([0.2, 1.1, -0.7]) if axes[0] is not None else np.array(1.3)
        scale = np.array([0.6, 1.4, 0.9]) if axes[1] is not None else np.array(0.8)
        rv = ir.RV(ir.VMap(ir.Normal(), axes, 3), constant(mean), constant(scale))
        value = mean + scale * np.array([-0.5, 0.3, 1.2])
        self.check_log_prob(rv, value, stats.norm.logpdf(value, mean, scale).sum())
        self.check_normal_samples(rv, mean, scale)

    @pytest.mark.parametrize("iid", [False, True])
    def test_vmap_nested_randomness(self, iid):
        if iid:
            op = ir.VMap(ir.VMap(ir.Normal(), (None, None), 3), (None, None), 2)
            parents = [constant(0.3), constant(1.2)]
            mean, scale = np.full((2, 3), 0.3), np.full((2, 3), 1.2)
        else:
            op = ir.VMap(ir.VMap(ir.Normal(), (None, 0)), (0, None))
            parents = [constant([0.2, 1.1]), constant([0.6, 1.4, 0.9])]
            mean = np.array([[0.2], [1.1]])
            scale = np.array([[0.6, 1.4, 0.9]])
        rv = ir.RV(op, *parents)
        value = mean + scale * np.arange(6).reshape(2, 3) / 5
        self.check_log_prob(rv, value, stats.norm.logpdf(value, mean, scale).sum())
        self.check_normal_samples(rv, mean, scale)

    @pytest.mark.parametrize("mapped_covariance", [False, True])
    def test_vmap_multivariate_log_prob(self, mapped_covariance):
        if ir.MultiNormal in self._ops_without_log_prob_support:
            pytest.skip("Backend does not support MultiNormal log probabilities")
        rv, means, covariances = multivariate_case(mapped_covariance)
        value = means + np.array([[0.2, -0.5], [0.7, 0.1], [-0.3, 0.8]])
        expected = sum(
            stats.multivariate_normal.logpdf(x, m, c) for x, m, c in zip(value, means, covariances)
        )
        self.check_log_prob(rv, value, expected)

    @pytest.mark.parametrize("mapped_covariance", [False, True])
    def test_vmap_multivariate_sampling(self, mapped_covariance):
        if ir.MultiNormal in self._ops_without_sampling_support:
            pytest.skip("Backend does not support MultiNormal sampling")
        rv, means, covariances = multivariate_case(mapped_covariance)
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 3, 2)
        whitened = np.stack(
            [
                np.linalg.solve(np.linalg.cholesky(c), (draws[:, i] - means[i]).T).T
                for i, c in enumerate(covariances)
            ],
            axis=1,
        )
        assert_independent_standardized(whitened)

    def test_vmap_matrix_valued_log_prob(self):
        if ir.Wishart in self._ops_without_log_prob_support:
            pytest.skip("Backend does not support Wishart log probabilities")
        degrees = np.array([7.5, 11.5])
        scales = np.array([[[1.2, 0.3], [0.3, 0.8]], [[0.7, -0.2], [-0.2, 1.5]]])
        rv = ir.RV(
            ir.VMap(ir.Wishart(), (0, 2)), constant(degrees), constant(np.moveaxis(scales, 0, 2))
        )
        values = scales * (degrees - 1)[:, None, None]
        assert rv.shape == (2, 2, 2)
        expected = sum(
            stats.wishart.logpdf(x, df=n, scale=s) for x, n, s in zip(values, degrees, scales)
        )
        self.check_log_prob(rv, values, expected)

    def test_vmap_matrix_valued_sampling(self):
        if ir.Wishart in self._ops_without_sampling_support:
            pytest.skip("Backend does not support Wishart sampling")
        degrees = np.array([7.5, 11.5])
        scales = np.array([[[1.2, 0.3], [0.3, 0.8]], [[0.7, -0.2], [-0.2, 1.5]]])
        rv = ir.RV(
            ir.VMap(ir.Wishart(), (0, 2)), constant(degrees), constant(np.moveaxis(scales, 0, 2))
        )
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 2, 2, 2)
        np.testing.assert_allclose(draws, draws.swapaxes(-1, -2), atol=1e-5, rtol=1e-5)
        assert np.all(np.linalg.eigvalsh(draws) > 0)
        entries = [(0, 0), (1, 0), (1, 1)]
        whitened = []
        for batch, (n, scale) in enumerate(zip(degrees, scales)):
            # Cov(X_ij, X_kl) = n * (scale_ik*scale_jl + scale_il*scale_jk).
            covariance = np.array(
                [
                    [
                        n * (scale[i, k] * scale[j, l] + scale[i, l] * scale[j, k])
                        for k, l in entries
                    ]
                    for i, j in entries
                ]
            )
            residual = np.stack(
                [draws[:, batch, i, j] - n * scale[i, j] for i, j in entries], axis=1
            )
            whitened.append(np.linalg.solve(np.linalg.cholesky(covariance), residual.T).T)
        # Wishart entries have heavier tails than the normal checks above.
        assert_independent_standardized(np.stack(whitened, axis=1), covariance_atol=0.16)

    def test_vmap_bernoulli(self):
        probabilities = np.array([0.2, 0.45, 0.8])
        rv = ir.RV(ir.VMap(ir.Bernoulli(), (0,)), constant(probabilities))
        value = np.array([0, 1, 1])
        self.check_log_prob(rv, value, stats.bernoulli.logpmf(value, probabilities).sum())
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 3)
        assert np.all((draws == 0) | (draws == 1))
        assert_independent_standardized(
            (draws - probabilities) / np.sqrt(probabilities * (1 - probabilities))
        )

    def test_vmap_categorical_nonleading_axis(self):
        probabilities = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.1, 0.3, 0.2], [0.2, 0.5, 0.2, 0.1]])
        rv = ir.RV(ir.VMap(ir.Categorical(), (1,)), constant(probabilities.T))
        value = np.array([3, 0, 1])
        self.check_log_prob(rv, value, np.log(probabilities[np.arange(3), value]).sum())
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 3)
        assert np.all((draws >= 0) & (draws < 4) & (draws == np.floor(draws)))
        frequencies = np.stack([(draws == k).mean(axis=0) for k in range(4)], axis=1)
        np.testing.assert_allclose(frequencies, probabilities, atol=0.04, rtol=0)

    def test_vmap_joint_graph_counts_shared_ancestor_once(self):
        m = ir.RV(ir.Normal(), constant(0.3), constant(1.2))
        scales = np.array([0.6, 1.4, 0.9])
        op = ir.VMap(ir.Normal(), (None, 0))
        y, z = ir.RV(op, m, constant(scales)), ir.RV(op, m, constant(scales))
        m_value, y_value, z_value = 0.7, np.array([0.2, 1.1, -0.3]), np.array([1.2, -0.4, 0.8])
        actual = self.ancestor_log_prob_flat(
            [z, m, y], [self.cast(z_value), self.cast(m_value), self.cast(y_value)]
        )
        expected = (
            stats.norm.logpdf(m_value, 0.3, 1.2)
            + stats.norm.logpdf(y_value, m_value, scales).sum()
            + stats.norm.logpdf(z_value, m_value, scales).sum()
        )
        assert np.asarray(actual).shape == ()
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        z_draws, m_draws, y_draws = map(
            np.asarray, self.ancestor_sample_flat([z, m, y], size=DRAWS)
        )
        standardized = np.concatenate(
            [
                ((m_draws - 0.3) / 1.2)[:, None],
                (y_draws - m_draws[:, None]) / scales,
                (z_draws - m_draws[:, None]) / scales,
            ],
            axis=1,
        )
        assert_independent_standardized(standardized)

    @pytest.mark.parametrize("map_outside", [False, True])
    def test_vmap_and_composite(self, map_outside):
        # y[i] ~ Normal(a[i]**2 + a[i], scale[i]).
        if map_outside:
            base = ir.Composite(2, [ir.Mul(), ir.Add(), ir.Normal()], [[0, 0], [2, 0], [3, 1]])
            op = ir.VMap(base, (0, 0))
        else:
            op = ir.Composite(
                2,
                [
                    ir.VMap(ir.Mul(), (0, 0)),
                    ir.VMap(ir.Add(), (0, 0)),
                    ir.VMap(ir.Normal(), (0, 0)),
                ],
                [[0, 0], [2, 0], [3, 1]],
            )
        a, scale = np.array([0.2, 1.1, -0.7]), np.array([0.6, 1.4, 0.9])
        rv = ir.RV(op, constant(a), constant(scale))
        mean, value = a * a + a, np.array([-0.3, 0.5, 1.2])
        self.check_log_prob(rv, value, stats.norm.logpdf(value, mean, scale).sum())
        self.check_normal_samples(rv, mean, scale)

    @pytest.mark.parametrize("map_outside", [False, True])
    def test_vmap_and_bijected(self, map_outside):
        # Both structures describe independent lognormals, with a summed Jacobian.
        if map_outside:
            bijector = ir.Bijector(ir.Exp(), ir.Log(), ir.Composite(2, [ir.Identity()], [[0]]))
            op = ir.VMap(ir.Bijected(ir.Normal(), bijector), (0, 0))
        else:
            log_det = ir.Composite(2, [ir.Constant(np.ones(3)), ir.Matmul()], [[], [0, 2]])
            bijector = ir.Bijector(ir.VMap(ir.Exp(), (0,)), ir.VMap(ir.Log(), (0,)), log_det)
            op = ir.Bijected(ir.VMap(ir.Normal(), (0, 0)), bijector)
        mean, scale = np.array([0.2, 1.1, -0.7]), np.array([0.6, 1.4, 0.9])
        rv = ir.RV(op, constant(mean), constant(scale))
        value = np.array([0.3, 1.7, 2.4])
        expected = (stats.norm.logpdf(np.log(value), mean, scale) - np.log(value)).sum()
        self.check_log_prob(rv, value, expected)
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 3)
        assert np.all(draws > 0)
        assert_independent_standardized((np.log(draws) - mean) / scale)
