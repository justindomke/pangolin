from collections.abc import Callable

from pangolin.ir import *
import numpy as np
from numpy.typing import ArrayLike
import pytest
from pangolin.testing.test_util import ancestor_sample_until_match
from .base import BackendTestBase
from .distribution_cases import DistributionCase, cases

probabilities = (0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999)


class DistributionTests(BackendTestBase):
    """
    Intended to be used as a mixin
    """

    @pytest.mark.parametrize("case", cases)
    def test_sampling(self, case: DistributionCase):
        if type(case.op) in self._ops_without_sampling_support:
            pytest.skip("Skipping because backend does not support this")

        input_rvs = [RV(Constant(x)) for x in case.parents]
        output_rv = RV(case.op, *input_rvs)
        expected_mean = case.mean()
        expected_std = case.std()
        expected_cov = case.cov()

        def testfun(samps_list):
            [samps] = samps_list
            samps = np.array(samps, copy=True)  # cast from JAX or pytorch or whatever

            match = True

            if expected_mean is not None:
                empirical_mean = np.mean(samps, axis=0)
                match &= np.all(
                    np.abs(empirical_mean - expected_mean) / np.linalg.norm(expected_mean) < 0.05
                )

            if expected_std is not None:
                empirical_std = np.std(samps, axis=0)
                match &= np.all(np.abs(empirical_std - expected_std) / expected_std < 0.05)

            if expected_cov is not None:
                empirical_cov = np.cov(samps.T)
                match &= np.all(
                    np.abs(empirical_cov - expected_cov) / np.linalg.norm(expected_cov) < 0.05
                )

            return match

        ancestor_sample_until_match(self.ancestor_sample_flat, [output_rv], testfun)

    def check_distribution_value(
        self,
        op: Op,
        values: list[ArrayLike],
        reference: Callable[..., ArrayLike],
        perturbations: list[list[ArrayLike]] | None = None,
    ):
        """Check a value and, when supplied, VJP directions against the reference."""
        # Backend rounding can move simplex points off support; perturb the original values.
        reference_values = [np.asarray(v, dtype=float) for v in values]
        cast_values = [np.asarray(self.cast(v)) for v in values]
        output = RV(op, *[RV(Constant(v)) for v in cast_values])
        [actual] = self.ancestor_sample_flat([output])
        expected = np.asarray(reference(*cast_values))
        assert np.shape(actual) == np.shape(expected) == output.shape
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6, equal_nan=False)

        if not perturbations or VJP in self._ops_without_eval_support:
            return
        active = [i for i in range(len(values)) if any(np.any(d[i]) for d in perturbations)]
        cast_values = [
            np.asarray(self.cast(v.astype(float))) if i in active else v
            for i, v in enumerate(cast_values)
        ]
        inputs = [RV(Constant(v)) for v in cast_values]
        cotangent = RV(Constant(np.full(output.shape, -0.7)))
        gradients = {}
        for i in active:
            vjp = VJP(op, i)
            if vjp in self._ops_without_vjp_support:
                continue
            [gradient] = self.ancestor_sample_flat([RV(vjp, cotangent, *inputs)])
            assert np.shape(gradient) == cast_values[i].shape
            assert np.all(np.isfinite(gradient))
            gradients[i] = np.asarray(gradient)

        tolerance = max(2e-6, 400 * np.finfo(np.asarray(actual).dtype).eps)
        for perturbation in perturbations:
            direction = [np.asarray(d) for d in perturbation]
            assert len(direction) == len(values)
            assert all(d.shape == v.shape for d, v in zip(direction, cast_values, strict=True))
            if any(np.any(direction[i]) and i not in gradients for i in active):
                continue
            h = 1e-5 * max(
                [1.0]
                + [
                    float(np.max(np.abs(v)))
                    for v, d in zip(reference_values, direction)
                    if np.any(d)
                ]
            )
            plus = [v + h * d for v, d in zip(reference_values, direction, strict=True)]
            minus = [v - h * d for v, d in zip(reference_values, direction, strict=True)]
            numerical = -0.7 * np.sum(np.asarray(reference(*plus)) - reference(*minus)) / (2 * h)
            analytic = sum(np.sum(g * direction[i]) for i, g in gradients.items())
            np.testing.assert_allclose(analytic, numerical, rtol=tolerance, atol=tolerance)

    @pytest.mark.parametrize("case", cases)
    def test_log_prob_op(self, case: DistributionCase):
        if (
            LogProb in self._ops_without_eval_support
            or type(case.op) in self._ops_without_log_prob_support
        ):
            pytest.skip("Backend does not support this LogProb Op")
        self.check_distribution_value(
            LogProb(case.op),
            [case.value, *case.parents],
            case.log_prob,
            [[np.zeros_like(case.value), *d] for d in case.perturbations]
            + [[d, *[np.zeros_like(p) for p in case.parents]] for d in case.value_perturbations],
        )

    @pytest.mark.parametrize("case", cases)
    def test_ancestor_log_prob(self, case: DistributionCase):
        if type(case.op) in self._ops_without_log_prob_support:
            pytest.skip("Backend does not support this ancestor log probability")
        value, *parents = [np.asarray(self.cast(v)) for v in [case.value, *case.parents]]
        output = RV(case.op, *[RV(Constant(p)) for p in parents])
        actual = self.ancestor_log_prob_flat([output], [self.cast(value)])
        expected = np.asarray(case.log_prob(value, *parents))
        assert np.shape(actual) == np.shape(expected) == ()
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6, equal_nan=False)

    @pytest.mark.parametrize("case", cases)
    def test_cdf_op(self, case: DistributionCase):
        if CDF in self._ops_without_eval_support or type(case.op) in self._ops_without_cdf_support:
            pytest.skip("Backend does not support this CDF")
        if np.shape(case.value) != ():
            pytest.skip("This test covers scalar distribution CDFs")
        self.check_distribution_value(
            CDF(case.op),
            [case.value, *case.parents],
            case.cdf,
            [[np.zeros_like(case.value), *d] for d in case.perturbations]
            + [[d, *[np.zeros_like(p) for p in case.parents]] for d in case.value_perturbations],
        )
        for p in probabilities:
            self.check_distribution_value(CDF(case.op), [case.quantile(p), *case.parents], case.cdf)

    @pytest.mark.parametrize("case", cases)
    def test_quantile_op(self, case: DistributionCase):
        if (
            Quantile in self._ops_without_eval_support
            or type(case.op) in self._ops_without_quantile_support
        ):
            pytest.skip("Backend does not support this quantile")
        if np.shape(case.value) != ():
            pytest.skip("Quantile requires a scalar distribution")
        for p in (0.0, *probabilities, 1.0):
            perturbations = None
            if p == 0.5:
                perturbations = [[0.0, *d] for d in case.perturbations] + [
                    [1.0, *[np.zeros_like(v) for v in case.parents]]
                ]
            self.check_distribution_value(
                Quantile(case.op),
                [p, *case.parents],
                case.quantile,
                perturbations,
            )

    @pytest.mark.parametrize("case", cases)
    def test_cdf_op_boundaries(self, case: DistributionCase):
        if CDF in self._ops_without_eval_support or type(case.op) in self._ops_without_cdf_support:
            pytest.skip("Backend does not support this CDF")
        if np.shape(case.value) != ():
            pytest.skip("This test covers scalar distribution CDFs")
        values = []
        for p, offset in [(0.0, -1.0), (1.0, 1.0)]:
            bound = np.asarray(case.quantile(p))
            if np.isfinite(bound):
                values.extend([bound, bound + offset])
        if not values:
            pytest.skip("This distribution has no finite support boundary")
        for value in values:
            self.check_distribution_value(CDF(case.op), [value, *case.parents], case.cdf)

    @pytest.mark.parametrize("case", cases)
    def test_discrete_cdf_op(self, case: DistributionCase):
        if CDF in self._ops_without_eval_support or type(case.op) in self._ops_without_cdf_support:
            pytest.skip("Backend does not support this CDF")
        if not case.op.discrete or np.shape(case.value) != ():
            pytest.skip("This test covers scalar discrete distribution CDFs")
        for p in probabilities:
            value = np.asarray(case.quantile(p))
            for offset in (-0.5, 0.0, 0.5):
                self.check_distribution_value(
                    CDF(case.op), [value + offset, *case.parents], case.cdf
                )
