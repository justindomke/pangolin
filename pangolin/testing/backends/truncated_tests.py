"""Backend-independent Truncated conformance tests using the shared flat callbacks.

CDF, Quantile, and LogProb are evaluated as ordinary deterministic RVs. References
use SciPy and explicit normalization. Invalid bounds must raise a numerical/value
error or produce NaN, rather than silently produce a valid distribution. These
tests do not prescribe PRNG splitting, endpoint densities, or gradient APIs.
"""

import numpy as np
import pytest
from scipy import stats

from pangolin import ir
from .base import BackendTestBase

DRAWS = 8192
BOUND_FLAGS = [(False, False), (True, False), (False, True), (True, True)]


def constant(value):
    return ir.RV(ir.Constant(value))


def exp_bijector(decreasing=False):
    if decreasing:
        forward = ir.Composite(1, [ir.Exp(), ir.Constant(-1.0), ir.Mul()], [[0], [], [1, 2]])
        inverse = ir.Composite(1, [ir.Constant(-1.0), ir.Mul(), ir.Log()], [[], [0, 1], [2]])
    else:
        forward, inverse = ir.Exp(), ir.Log()
    return ir.Bijector(
        forward,
        inverse,
        ir.Composite(2, [ir.Identity()], [[0]]),
        sign=ir.Constant(-1 if decreasing else 1),
    )


def check_uniform_probabilities(values):
    values = np.asarray(values)
    assert np.isfinite(values).all()
    assert np.all((values >= 0) & (values <= 1))
    assert stats.kstest(values, "uniform").statistic < 0.035


class TruncatedTests(BackendTestBase):
    """Check truncation's normalized law, composition, and runtime bound contract."""

    def truncated_eval(self, op, parents, values):
        rv = ir.RV(op, *map(constant, parents))
        actual = np.asarray(self.ancestor_log_prob_flat([rv], [self.cast(values)]))
        assert actual.shape == ()
        return actual

    def truncated_function(self, wrapper, op, parents, value):
        rv = ir.RV(wrapper(op), constant(value), *map(constant, parents))
        [actual] = self.ancestor_sample_flat([rv])
        assert np.asarray(actual).shape == rv.shape
        return np.asarray(actual)

    def check_truncated_law(self, op, parents, reference, lo, hi, cdf_atol=3e-6):
        """Compare all four interpretations against a normalized reference CDF."""
        a, b = reference.cdf(lo), reference.cdf(hi)
        probabilities = [0.15, 0.45, 0.8]
        for probability in probabilities:
            value = reference.ppf(a + probability * (b - a))
            expected_logp = reference.logpdf(value) - np.log(b - a)
            np.testing.assert_allclose(
                self.truncated_eval(op, parents, value), expected_logp, rtol=3e-5, atol=3e-5
            )
            np.testing.assert_allclose(
                self.truncated_function(ir.LogProb, op, parents, value),
                expected_logp,
                rtol=3e-5,
                atol=3e-5,
            )
            np.testing.assert_allclose(
                self.truncated_function(ir.CDF, op, parents, value),
                probability,
                atol=cdf_atol,
                rtol=3e-6,
            )
            np.testing.assert_allclose(
                self.truncated_function(ir.Quantile, op, parents, probability),
                value,
                atol=3e-5,
                rtol=3e-5,
            )
        rv = ir.RV(op, *map(constant, parents))
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS,)
        assert np.all((draws >= lo) & (draws <= hi))
        check_uniform_probabilities((reference.cdf(draws) - a) / (b - a))

    @pytest.mark.parametrize("lower,upper", BOUND_FLAGS)
    @pytest.mark.parametrize("family", ["normal", "uniform", "exponential"])
    def test_truncated_primitive_all_bound_configurations(self, lower, upper, family):
        if family == "normal":
            base, parameters, reference, lo, hi = (
                ir.Normal(),
                (0.3, 0.8),
                stats.norm(0.3, 0.8),
                -0.5,
                1.4,
            )
        elif family == "uniform":
            base, parameters, reference, lo, hi = (
                ir.Uniform(),
                (-2.0, 3.0),
                stats.uniform(-2, 5),
                -0.5,
                1.4,
            )
        else:
            base, parameters, reference, lo, hi = (
                ir.Exponential(),
                (1.3,),
                stats.expon(scale=1 / 1.3),
                0.2,
                1.7,
            )
        op = ir.Truncated(base, lower=lower, upper=upper)
        parents = ((lo,) if lower else ()) + ((hi,) if upper else ()) + parameters
        self.check_truncated_law(
            op, parents, reference, lo if lower else -np.inf, hi if upper else np.inf
        )

    @pytest.mark.parametrize("lo,hi", [(0.3, 0.31), (2.0, 2.5), (-2.5, -2.0)])
    def test_truncated_narrow_and_moderate_tail_intervals(self, lo, hi):
        op, parents = ir.Truncated(ir.Normal()), (lo, hi, 0.0, 1.0)
        # Subtracting nearby float32 CDF values amplifies their rounding error.
        self.check_truncated_law(op, parents, stats.norm(), lo, hi, cdf_atol=3e-5)
        points, weights = np.polynomial.legendre.leggauss(32)
        values = lo + (points + 1) * (hi - lo) / 2
        # Evaluate many scalar densities as a VMap; integrate the actual backend output.
        rv = ir.RV(
            ir.VMap(ir.LogProb(op), (0, None, None, None, None)),
            constant(values),
            *map(constant, parents),
        )
        [logps] = self.ancestor_sample_flat([rv])
        mass = np.dot(weights, np.exp(logps)) * (hi - lo) / 2
        np.testing.assert_allclose(mass, 1, atol=8e-5, rtol=0)

    @pytest.mark.parametrize("truncation_outside", [False, True])
    def test_truncated_composite(self, truncation_outside):
        # Scale is computed within the Composite from a log-scale parent.
        if truncation_outside:
            base = ir.Composite(2, [ir.Exp(), ir.Normal()], [[1], [0, 2]])
            op = ir.Truncated(base)
        else:
            op = ir.Composite(4, [ir.Exp(), ir.Truncated(ir.Normal())], [[3], [0, 1, 2, 4]])
        self.check_truncated_law(op, (-0.5, 1.4, 0.3, np.log(0.8)), stats.norm(0.3, 0.8), -0.5, 1.4)

    def test_truncated_zero_input_base(self):
        base = ir.Composite(0, [ir.Constant(0.3), ir.Constant(0.8), ir.Normal()], [[], [], [0, 1]])
        self.check_truncated_law(ir.Truncated(base), (-0.5, 1.4), stats.norm(0.3, 0.8), -0.5, 1.4)

    @pytest.mark.parametrize("lower,upper", BOUND_FLAGS)
    def test_truncated_bijected_increasing(self, lower, upper):
        op = ir.Truncated(ir.Bijected(ir.Normal(), exp_bijector()), lower=lower, upper=upper)
        parents = ((0.4,) if lower else ()) + ((3.0,) if upper else ()) + (0.3, 0.8)
        self.check_truncated_law(
            op,
            parents,
            stats.lognorm(0.8, scale=np.exp(0.3)),
            0.4 if lower else 0,
            3.0 if upper else np.inf,
        )

    @pytest.mark.parametrize("lower,upper", BOUND_FLAGS)
    def test_truncated_bijected_decreasing(self, lower, upper):
        op = ir.Truncated(ir.Bijected(ir.Normal(), exp_bijector(True)), lower=lower, upper=upper)
        parents = ((-3.0,) if lower else ()) + ((-0.4,) if upper else ()) + (0.3, 0.8)
        reference = stats.lognorm(0.8, scale=np.exp(0.3))
        a = reference.sf(3.0) if lower else 0.0
        b = reference.sf(0.4) if upper else 1.0
        for p in [0.15, 0.45, 0.8]:
            value = -reference.isf(a + p * (b - a))
            expected = stats.lognorm.logpdf(-value, 0.8, scale=np.exp(0.3)) - np.log(b - a)
            np.testing.assert_allclose(self.truncated_eval(op, parents, value), expected, atol=3e-5)
            np.testing.assert_allclose(
                self.truncated_function(ir.CDF, op, parents, value), p, atol=3e-6
            )
            np.testing.assert_allclose(
                self.truncated_function(ir.Quantile, op, parents, p), value, atol=3e-5, rtol=3e-5
            )
        rv = ir.RV(op, *map(constant, parents))
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS,)
        assert np.all(draws < 0)
        check_uniform_probabilities((reference.sf(-draws) - a) / (b - a))

    def test_bijected_truncated(self):
        op = ir.Bijected(ir.Truncated(ir.Normal()), exp_bijector())
        reference = stats.lognorm(0.8, scale=np.exp(0.3))
        self.check_truncated_law(op, (-0.5, 1.4, 0.3, 0.8), reference, np.exp(-0.5), np.exp(1.4))

    @pytest.mark.parametrize("inner_flags", BOUND_FLAGS)
    def test_truncated_nested(self, inner_flags):
        lower, upper = inner_flags
        inner = ir.Truncated(ir.Normal(), lower=lower, upper=upper)
        parents = (-0.3, 0.8) + ((-1.0,) if lower else ()) + ((2.0,) if upper else ()) + (0.3, 0.8)
        self.check_truncated_law(ir.Truncated(inner), parents, stats.norm(0.3, 0.8), -0.3, 0.8)

    def test_truncated_vmap(self):
        lo, hi = np.array([-0.5, 0.2, -0.2]), np.array([1.4, 1.8, 0.9])
        means, scale = np.array([0.3, 0.8, -0.1]), 0.7
        op = ir.VMap(ir.Truncated(ir.Normal()), (0, 0, 0, None))
        rv = ir.RV(op, *map(constant, [lo, hi, means, scale]))
        values = np.array([0.6, 0.9, 0.4])
        reference = stats.truncnorm(
            (lo - means) / scale, (hi - means) / scale, loc=means, scale=scale
        )
        actual = self.ancestor_log_prob_flat([rv], [self.cast(values)])
        assert np.asarray(actual).shape == ()
        expected = stats.truncnorm.logpdf(
            values, (lo - means) / scale, (hi - means) / scale, loc=means, scale=scale
        ).sum()
        np.testing.assert_allclose(actual, expected, atol=3e-5)
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 3)
        probabilities = reference.cdf(draws)
        for column in probabilities.T:
            check_uniform_probabilities(column)
        np.testing.assert_allclose(
            np.cov(probabilities, rowvar=False), np.eye(3) / 12, atol=0.006, rtol=0
        )

    def test_truncated_scan(self):
        # x[t] ~ Truncated(Normal(x[t-1], 0.8), -1, 2).
        step = ir.Composite(
            2,
            [ir.Constant(-1.0), ir.Constant(2.0), ir.Truncated(ir.Normal())],
            [[], [], [2, 3, 0, 1]],
        )
        rv = ir.RV(ir.Scan(step, 4, (None,)), constant(0.3), constant(0.8))
        values = np.array([0.5, -0.2, 0.8, 1.1])
        means = np.r_[0.3, values[:-1]]
        expected = stats.truncnorm.logpdf(
            values, (-1 - means) / 0.8, (2 - means) / 0.8, loc=means, scale=0.8
        ).sum()
        actual = self.ancestor_log_prob_flat([rv], [self.cast(values)])
        assert np.asarray(actual).shape == ()
        np.testing.assert_allclose(actual, expected, atol=3e-5)
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS, 4)
        means = np.concatenate((np.full((DRAWS, 1), 0.3), draws[:, :-1]), axis=1)
        probabilities = stats.truncnorm.cdf(
            draws, (-1 - means) / 0.8, (2 - means) / 0.8, loc=means, scale=0.8
        )
        assert np.all((draws >= -1) & (draws <= 2))
        for column in probabilities.T:
            check_uniform_probabilities(column)
        np.testing.assert_allclose(
            np.cov(probabilities, rowvar=False), np.eye(4) / 12, atol=0.006, rtol=0
        )

    @pytest.mark.parametrize(
        "value,expected_cdf", [(-1.0, 0.0), (0.4, 0.0), (3.0, 1.0), (4.0, 1.0)]
    )
    def test_truncated_cdf_at_and_outside_bounds(self, value, expected_cdf):
        # The lower outside query is outside even the Log bijector's domain.
        op = ir.Truncated(ir.Bijected(ir.Normal(), exp_bijector()))
        parents = (0.4, 3.0, 0.3, 0.8)
        np.testing.assert_allclose(
            self.truncated_function(ir.CDF, op, parents, value), expected_cdf, atol=3e-6
        )
        if value < 0.4 or value > 3:
            assert np.isneginf(self.truncated_eval(op, parents, value))
            assert np.isneginf(self.truncated_function(ir.LogProb, op, parents, value))

    @pytest.mark.parametrize("probability,expected", [(0.0, -0.5), (1.0, 1.4)])
    def test_truncated_quantile_finite_endpoints(self, probability, expected):
        actual = self.truncated_function(
            ir.Quantile, ir.Truncated(ir.Normal()), (-0.5, 1.4, 0.3, 0.8), probability
        )
        np.testing.assert_allclose(actual, expected, atol=3e-6)

    @pytest.mark.parametrize(
        "lower,upper,bounds",
        [
            (True, True, (0.0, 0.8)),
            (True, True, (0.2, 1.0)),
            (True, True, (-0.1, 0.8)),
            (True, True, (0.2, 1.1)),
            (True, True, (0.8, 0.2)),
            (True, True, (0.5, 0.5)),
            (True, False, (np.inf,)),
            (True, False, (-np.inf,)),
            (True, False, (np.nan,)),
            (False, True, (np.inf,)),
            (False, True, (-np.inf,)),
            (False, True, (np.nan,)),
            (True, False, (0.0,)),
            (False, True, (1.0,)),
        ],
    )
    def test_truncated_invalid_bounds(self, lower, upper, bounds):
        op = ir.Truncated(ir.Uniform(), lower=lower, upper=upper)
        self.check_invalid_truncation(op, (*bounds, 0.0, 1.0))

    def check_invalid_truncation(self, op, parents):
        rv = ir.RV(op, *map(constant, parents))
        operations = [lambda: self.ancestor_sample_flat([rv])[0]]
        for value in [0.5, -10.0, 10.0]:
            operations.append(lambda value=value: self.truncated_eval(op, parents, value))
            for wrapper in [ir.CDF, ir.LogProb]:
                operations.append(
                    lambda value=value, wrapper=wrapper: self.truncated_function(
                        wrapper, op, parents, value
                    )
                )
        operations.append(lambda: self.truncated_function(ir.Quantile, op, parents, 0.5))
        for operation in operations:
            try:
                actual = operation()
            except (ValueError, FloatingPointError):
                continue
            assert np.isnan(
                np.asarray(actual)
            ).all(), "Invalid truncation must not return a valid result"

    @pytest.mark.parametrize(
        "bounds", [(0.2, 0.8, 0.0, 0.9), (0.1, 0.8, 0.1, 0.9), (0.05, 0.8, 0.1, 0.9)]
    )
    def test_truncated_nested_invalid_bounds(self, bounds):
        self.check_invalid_truncation(ir.Truncated(ir.Truncated(ir.Uniform())), (*bounds, 0.0, 1.0))

    def test_truncated_random_parent_controls_bounds_and_location(self):
        mean = ir.RV(ir.Normal(), constant(0.3), constant(0.8))
        lo = ir.RV(ir.Add(), mean, constant(-0.5))
        hi = ir.RV(ir.Add(), mean, constant(1.4))
        rv = ir.RV(ir.Truncated(ir.Normal()), lo, hi, mean, constant(0.7))
        mean_value, value = 1.1, 1.3
        expected = stats.norm.logpdf(mean_value, 0.3, 0.8) + stats.truncnorm.logpdf(
            value, -0.5 / 0.7, 1.4 / 0.7, loc=mean_value, scale=0.7
        )
        actual = self.ancestor_log_prob_flat([rv, mean], list(map(self.cast, [value, mean_value])))
        assert np.asarray(actual).shape == ()
        np.testing.assert_allclose(actual, expected, atol=3e-5)
        draws, means = map(np.asarray, self.ancestor_sample_flat([rv, mean], size=DRAWS))
        assert draws.shape == means.shape == (DRAWS,)
        assert np.all((draws >= means - 0.5) & (draws <= means + 1.4))
        probabilities = stats.truncnorm.cdf(draws - means, -0.5 / 0.7, 1.4 / 0.7, scale=0.7)
        check_uniform_probabilities(probabilities)
        parent_probabilities = stats.norm.cdf(means, 0.3, 0.8)
        check_uniform_probabilities(parent_probabilities)
        np.testing.assert_allclose(
            np.cov([parent_probabilities, probabilities]), np.eye(2) / 12, atol=0.006, rtol=0
        )

    def test_truncated_no_bounds_needs_no_cdf(self):
        # Without a sign this bijection offers density and sampling, but no CDF.
        bijector = ir.Bijector(ir.Exp(), ir.Log(), ir.Composite(2, [ir.Identity()], [[0]]))
        op = ir.Truncated(ir.Bijected(ir.Normal(), bijector), lower=False, upper=False)
        parents = (0.3, 0.8)
        expected = stats.lognorm.logpdf(1.2, 0.8, scale=np.exp(0.3))
        np.testing.assert_allclose(self.truncated_eval(op, parents, 1.2), expected, atol=3e-5)
        rv = ir.RV(op, *map(constant, parents))
        [draws] = self.ancestor_sample_flat([rv], size=DRAWS)
        draws = np.asarray(draws)
        assert draws.shape == (DRAWS,)
        check_uniform_probabilities(stats.lognorm.cdf(draws, 0.8, scale=np.exp(0.3)))
