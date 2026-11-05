"""Gradients of deterministic expressions, including explicit LogProb operations.

Primitive cases come from the value-test tables and shared distribution cases.
References use NumPy/SciPy with support-preserving finite differences. No prior
factors or auxiliary likelihoods are needed.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy import stats

from pangolin import ir
from .base import BackendTestBase
from .deterministic_tests import testdata as deterministic_cases, fixed_testdata, index_cases
from .distribution_cases import (
    DistributionCase,
    cases as distribution_cases,
)
from .truncated_tests import exp_bijector


def constant(value):
    return ir.RV(ir.Constant(value))


def placeholder(value):
    # Boundary values replace these zeros; the Constant itself must not be evaluated.
    return constant(np.zeros_like(value, dtype=float))


def fixed_point(domain, index=0):
    """Well-conditioned interior representatives of the existing tables' domains."""
    if domain == "real":
        return 0.4 + 0.3 * index
    if domain == "positive":
        return 1.3 + 0.2 * index
    if domain == "vector":
        return np.array([0.3, -0.5, 1.1])
    if domain == "positive-vector":
        return np.array([1.2, 2.3, 1.7])
    if domain == "simplex":
        return np.array([0.2, 0.3, 0.5])
    if domain == "matrix":
        return np.array([[1.6, 0.2, -0.1], [0.1, 1.3, 0.3], [0.2, -0.1, 1.5]])
    if domain == "positive-definite":
        return np.array([[1.7, 0.2, -0.1], [0.2, 1.3, 0.1], [-0.1, 0.1, 1.5]])
    if domain == "rectangular-matrix":
        return np.arange(15).reshape(3, 5) / 10 - 0.7
    if isinstance(domain, tuple):
        return domain[0] + 0.31 * (domain[1] - domain[0])
    if isinstance(domain, set):
        return sorted(domain)[len(domain) // 2]
    raise ValueError(f"No gradient test point for {domain}")


def directions(values, domains):
    """Coordinate directions, or a basis of symmetric/simplex tangent directions."""
    result = []
    for k, (value, domain) in enumerate(zip(values, domains, strict=True)):
        shape = np.shape(value)
        if domain == "simplex":
            for i in range(shape[0] - 1):
                direction = np.zeros(shape)
                direction[i], direction[-1] = 1, -1
                result.append((k, direction))
        elif domain == "positive-definite":
            for i in range(shape[0]):
                for j in range(i + 1):
                    direction = np.zeros(shape)
                    direction[i, j] = direction[j, i] = 1
                    result.append((k, direction))
        else:
            for index in np.ndindex(shape):
                direction = np.zeros(shape)
                direction[index] = 1
                result.append((k, direction))
    return result


def weights(shape):
    values = np.arange(np.prod(shape)).reshape(shape)
    return (0.3 + 0.1 * values) * np.where(values % 2, -1, 1)


def scalarize(output):
    """A nonuniform weighted sum tests array outputs without a Jacobian callback."""
    if output.shape == ():
        return output
    terms = []
    w = weights(output.shape)
    for index in np.ndindex(output.shape):
        item = ir.RV(ir.Index(), output, *map(constant, index))
        terms.append(ir.RV(ir.Mul(), item, constant(w[index])))
    total = terms[0]
    for term in terms[1:]:
        total = ir.RV(ir.Add(), total, term)
    return total


class GradientTests(BackendTestBase):
    """Supply value_and_grad(output, inputs, input_values) -> (scalar, gradients).

    Inputs are distinct RVs forming a graph boundary: their Ops and ancestors
    are ignored. Every remaining upstream operation must be deterministic and
    the output must be scalar. Gradient shapes and order match inputs, including
    zeros for unused inputs. Inputs may themselves be deterministic or random.
    Tests differentiate floating values in supplied coordinates, without
    unconstraining. Simplex and covariance derivatives are checked tangentially.
    """

    value_and_grad: Callable

    def check_gradients(
        self, output, inputs, values, reference, domains=None, expected=None, *, perturbations=None
    ):
        values = [np.asarray(v, dtype=float) for v in values]
        cast_values = [self.cast(v) for v in values]
        value, gradients = self.value_and_grad(scalarize(output), inputs, cast_values)
        assert np.asarray(value).shape == ()
        assert len(gradients) == len(inputs)
        for rv, point, gradient in zip(inputs, values, gradients, strict=True):
            assert np.asarray(gradient).shape == point.shape == rv.shape
            assert np.isfinite(gradient).all()

        def evaluate(values):
            result = np.asarray(reference(*values))
            assert result.shape == output.shape
            return (
                float(result)
                if result.shape == ()
                else float(np.sum(weights(result.shape) * result))
            )

        eps = max(np.finfo(np.asarray(v).dtype).eps for v in [value, *cast_values])
        tolerance = float(max(2e-6, 400 * eps))
        np.testing.assert_allclose(value, evaluate(values), rtol=tolerance, atol=tolerance)
        if expected is not None:
            for actual, exact in zip(gradients, expected, strict=True):
                np.testing.assert_allclose(actual, exact, rtol=tolerance, atol=tolerance)
        if perturbations is None:
            perturbations = []
            for k, direction in directions(values, domains or [None] * len(values)):
                joint = [np.zeros_like(v) for v in values]
                joint[k] = direction
                perturbations.append(joint)
        for direction in perturbations:
            assert len(direction) == len(values)
            for v, d in zip(values, direction, strict=True):
                assert np.shape(v) == np.shape(d)
            # References are evaluated in NumPy float64 even for float32 backends.
            h = 1e-5 * max(
                [1.0] + [float(np.max(np.abs(v))) for v, d in zip(values, direction) if np.any(d)]
            )
            plus = [v + h * d for v, d in zip(values, direction, strict=True)]
            minus = [v - h * d for v, d in zip(values, direction, strict=True)]
            numerical = (evaluate(plus) - evaluate(minus)) / (2 * h)
            analytic = sum(
                np.sum(np.asarray(g) * d) for g, d in zip(gradients, direction, strict=True)
            )
            np.testing.assert_allclose(analytic, numerical, atol=tolerance, rtol=tolerance)

    def check_op(self, op, values, reference, domains=None, active=None, *, perturbations=None):
        active = list(range(len(values))) if active is None else active
        parents = [placeholder(v) if i in active else constant(v) for i, v in enumerate(values)]

        def selected_reference(*args):
            complete = list(values)
            for i, value in zip(active, args, strict=True):
                complete[i] = value
            return reference(*complete)

        self.check_gradients(
            ir.RV(op, *parents),
            [parents[i] for i in active],
            [values[i] for i in active],
            selected_reference,
            None if domains is None else [domains[i] for i in active],
            perturbations=(
                None
                if perturbations is None
                else [[direction[i] for i in active] for direction in perturbations]
            ),
        )

    @pytest.mark.parametrize("op,reference,domains", deterministic_cases)
    def test_gradient_deterministic_op(self, op, reference, domains):
        values = [fixed_point(domain, i) for i, domain in enumerate(domains)]
        self.check_op(op(), values, reference, domains)

    @pytest.mark.parametrize("case", distribution_cases)
    def test_gradient_distribution_log_prob(self, case: DistributionCase):
        perturbations = [
            [np.zeros_like(case.value), *direction] for direction in case.perturbations
        ] + [
            [direction, *[np.zeros_like(p) for p in case.parents]]
            for direction in case.value_perturbations
        ]
        values = [case.value, *case.parents]
        active = [i for i in range(len(values)) if any(np.any(d[i]) for d in perturbations)]
        self.check_op(
            ir.LogProb(case.op), values, case.log_prob, active=active, perturbations=perturbations
        )

    def test_gradient_empty_inputs(self):
        self.check_gradients(constant(2.3), [], [], lambda: 2.3, expected=[])

    @pytest.mark.parametrize("perturbations", [None, [], [[1.0, 2.0], [-0.5, 1.0]]])
    def test_gradient_joint_perturbations(self, perturbations):
        x, y = placeholder(0), placeholder(0)
        self.check_gradients(
            ir.RV(ir.Mul(), x, y),
            [x, y],
            [0.7, 1.3],
            lambda x, y: x * y,
            expected=[1.3, 0.7],
            perturbations=perturbations,
        )

    def test_gradient_output_is_boundary(self):
        x = ir.RV(ir.Normal(), constant(0), constant(1))
        self.check_gradients(x, [x], [0.4], lambda x: x, expected=[1.0])

    def test_gradient_boundary_cuts_random_and_invalid_ancestors(self):
        upstream = ir.RV(ir.Normal(), constant(0), constant(1))
        invalid = ir.RV(ir.Log(), constant(-1.0))
        boundary = ir.RV(ir.Add(), upstream, invalid)
        output = ir.RV(ir.Mul(), boundary, boundary)
        self.check_gradients(output, [boundary], [0.7], lambda x: x * x, expected=[1.4])

    def test_gradient_shared_expression_order_and_unused_input(self):
        x, y, unused = placeholder(0), placeholder(0), placeholder(np.zeros(2))
        square = ir.RV(ir.Mul(), x, x)
        shared = ir.RV(ir.Add(), square, x)
        output = ir.RV(ir.Add(), ir.RV(ir.Mul(), shared, y), shared)
        self.check_gradients(
            output,
            [y, unused, x],
            [0.7, np.array([1.0, 2.0]), 0.4],
            lambda y, u, x: (x * x + x) * (y + 1),
            expected=[0.56, np.zeros(2), 3.06],
        )

    def test_gradient_boundary_ancestor_has_an_unblocked_path(self):
        x = placeholder(0)
        middle = ir.RV(ir.Mul(), x, x)
        output = ir.RV(ir.Add(), middle, x)
        self.check_gradients(
            output, [middle, x], [0.7, 0.4], lambda m, x: m + x, expected=[1.0, 1.0]
        )

    def test_gradient_rejects_duplicate_inputs(self):
        x = placeholder(0)
        with pytest.raises(ValueError):
            self.value_and_grad(x, [x, x], [self.cast(0.3), self.cast(0.7)])

    def test_gradient_rejects_nonscalar_output(self):
        x = placeholder(np.zeros(2))
        with pytest.raises(ValueError):
            self.value_and_grad(x, [x], [self.cast(np.array([0.3, 0.7]))])

    def test_gradient_rejects_unsupplied_random_node(self):
        x = ir.RV(ir.Normal(), constant(0), constant(1))
        with pytest.raises(ValueError):
            self.value_and_grad(x, [], [])

    def test_gradient_rejects_wrong_input_shapes_and_counts(self):
        x = placeholder(0)
        with pytest.raises(ValueError):
            self.value_and_grad(x, [x], [self.cast(np.array([0.3]))])
        with pytest.raises(ValueError):
            self.value_and_grad(x, [x], [])
        with pytest.raises(ValueError):
            self.value_and_grad(x, [], [self.cast(0.3)])

    @pytest.mark.parametrize("axes", [(0, None), (None, 0), (0, 0), (None, None)])
    def test_gradient_vmap_log_prob(self, axes):
        mean = 0.3 if axes[0] is None else np.array([0.3, -0.2, 0.7])
        scale = 0.8 if axes[1] is None else np.array([0.7, 1.1, 0.6])
        self.check_op(
            ir.LogProb(ir.VMap(ir.Normal(), axes, 3)),
            [np.array([0.5, -0.1, 0.3]), mean, scale],
            lambda x, m, s: stats.norm.logpdf(x, m, s).sum(),
        )

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_gradient_vmap_nonleading_matmul(self, axis):
        self.check_op(
            ir.VMap(ir.Matmul(), (axis, None)),
            [np.array([[1.3, 0.2], [-0.4, 0.8]]), np.array([0.3, -0.2])],
            lambda a, b: np.moveaxis(a, axis, 0) @ b,
        )

    @pytest.mark.parametrize("map_outside", [False, True])
    def test_gradient_scan_vmap_log_prob(self, map_outside):
        path = np.array([[0.3, -0.1], [-0.2, 0.4], [0.7, 0.2]])
        if map_outside:
            op = ir.VMap(ir.Scan(ir.Normal(), 3, (None,)), (0, None))
            path = path.T
        else:
            op = ir.Scan(ir.VMap(ir.Normal(), (0, None)), 3, (None,))

        def reference(path, start, scale):
            rows = path.T if map_outside else path
            previous = np.concatenate([start[None], rows[:-1]])
            return stats.norm.logpdf(rows, previous, scale).sum()

        self.check_op(ir.LogProb(op), [path, np.array([0.1, -0.4]), 0.8], reference)

    def test_gradient_scan_carry_and_shared_parameter(self):
        step = ir.Composite(3, [ir.Mul(), ir.Add()], [[0, 1], [3, 2]])

        def reference(start, multiplier, increments):
            result = []
            for increment in increments:
                start = start * multiplier + increment
                result.append(start)
            return np.array(result)

        self.check_op(
            ir.Scan(step, 4, (None, 0)),
            [0.3, 0.7, np.array([0.2, -0.3, 0.1, 0.4])],
            reference,
        )

    def test_gradient_nested_scan_log_prob(self):
        inner = ir.Scan(ir.Normal(), 3, (None,))
        step = ir.Composite(3, [ir.Index(), inner], [[0, 1], [3, 2]])

        def reference(path, start, index, scale):
            previous_rows = np.concatenate([start[None], path[:-1]])
            previous = np.column_stack([previous_rows[:, int(index)], path[:, :-1]])
            return stats.norm.logpdf(path, previous, scale).sum()

        self.check_op(
            ir.LogProb(ir.Scan(step, 2, (None, None))),
            [np.array([[0.1, 0.4, -0.2], [0.5, 0.2, 0.7]]), np.array([0.3, -0.1, 0.4]), 0, 0.8],
            reference,
            active=[0, 1, 3],
        )

    @pytest.mark.parametrize("family", ["normal", "uniform", "exponential"])
    @pytest.mark.parametrize(
        "lower,upper", [(False, False), (True, False), (False, True), (True, True)]
    )
    def test_gradient_truncated_log_prob(self, family, lower, upper):
        if family == "normal":
            base, parameters, lo, hi = ir.Normal(), [0.3, 0.8], -0.5, 1.4
            distribution = lambda m, s: stats.norm(m, s)
        elif family == "uniform":
            base, parameters, lo, hi = ir.Uniform(), [-2.0, 3.0], -0.5, 1.4
            distribution = lambda a, b: stats.uniform(a, b - a)
        else:
            base, parameters, lo, hi = ir.Exponential(), [1.3], 0.2, 1.7
            distribution = lambda rate: stats.expon(scale=1 / rate)

        def reference(x, *args):
            dist: Any = distribution(*args[int(lower) + int(upper) :])
            cdf_lo = dist.cdf(args[0]) if lower else 0.0
            cdf_hi = dist.cdf(args[int(lower)]) if upper else 1.0
            return dist.logpdf(x) - np.log(cdf_hi - cdf_lo)

        self.check_op(
            ir.LogProb(ir.Truncated(base, lower=lower, upper=upper)),
            [0.6, *([lo] if lower else []), *([hi] if upper else []), *parameters],
            reference,
        )

    @pytest.mark.parametrize("wrapper", [ir.CDF, ir.Quantile, ir.LogProb])
    @pytest.mark.parametrize("decreasing", [False, True])
    def test_gradient_truncated_bijected(self, wrapper, decreasing):
        base = ir.Bijected(ir.Normal(), exp_bijector(decreasing))
        bounds = [-3.0, -0.4] if decreasing else [0.4, 3.0]
        query = 0.6 if wrapper is ir.Quantile else (-1.2 if decreasing else 1.2)

        def reference(query, lo, hi, mean, scale):
            dist: Any = stats.lognorm(scale, scale=np.exp(mean))
            cdf = (lambda x: dist.sf(-x)) if decreasing else dist.cdf
            ppf = (lambda p: -dist.isf(p)) if decreasing else dist.ppf
            mass = cdf(hi) - cdf(lo)
            if wrapper is ir.CDF:
                return (cdf(query) - cdf(lo)) / mass
            if wrapper is ir.Quantile:
                return ppf(cdf(lo) + query * mass)
            return dist.logpdf(-query if decreasing else query) - np.log(mass)

        self.check_op(wrapper(ir.Truncated(base)), [query, *bounds, 0.3, 0.8], reference)

    def test_gradient_nested_truncation_cancels_inner_bounds(self):
        def reference(x, lo, hi, inner_lo, inner_hi, mean, scale):
            dist: Any = stats.norm(mean, scale)
            return dist.logpdf(x) - np.log(dist.cdf(hi) - dist.cdf(lo))

        self.check_op(
            ir.LogProb(ir.Truncated(ir.Truncated(ir.Normal()))),
            [0.5, -0.3, 0.8, -1.0, 2.0, 0.3, 0.8],
            reference,
        )

    def test_gradient_scan_truncated_log_prob(self):
        step = ir.Composite(4, [ir.Truncated(ir.Normal())], [[1, 2, 0, 3]])

        def reference(path, start, lo, hi, scale):
            previous = np.concatenate([[start], path[:-1]])
            return stats.truncnorm.logpdf(
                path, (lo - previous) / scale, (hi - previous) / scale, loc=previous, scale=scale
            ).sum()

        self.check_op(
            ir.LogProb(ir.Scan(step, 3, (None, None, None))),
            [np.array([0.4, -0.1, 0.7]), 0.3, -1.0, 2.0, 0.8],
            reference,
        )

    @pytest.mark.parametrize("wrapper", [ir.CDF, ir.Quantile])
    @pytest.mark.parametrize("family", ["normal", "uniform", "exponential"])
    def test_gradient_truncated_cdf_and_quantile(self, wrapper, family):
        if family == "normal":
            base, values = ir.Normal(), [-0.5, 1.4, 0.3, 0.8]
            distribution = lambda m, s: stats.norm(m, s)
        elif family == "uniform":
            base, values = ir.Uniform(), [-0.5, 1.4, -2.0, 3.0]
            distribution = lambda a, b: stats.uniform(a, b - a)
        else:
            base, values = ir.Exponential(), [0.2, 1.7, 1.3]
            distribution = lambda rate: stats.expon(scale=1 / rate)

        def reference(query, lo, hi, *parameters):
            dist = distribution(*parameters)
            mass = dist.cdf(hi) - dist.cdf(lo)
            if wrapper is ir.CDF:
                return (dist.cdf(query) - dist.cdf(lo)) / mass
            return dist.ppf(dist.cdf(lo) + query * mass)

        self.check_op(wrapper(ir.Truncated(base)), [0.6, *values], reference)

    @pytest.mark.parametrize("scan", [False, True])
    def test_gradient_multivariate_loop_log_prob(self, scan):
        values = [
            np.array([0.3, -0.2]),
            np.array([0.8, 1.1]),
            np.array([[0.1, 0.4], [0.5, -0.1], [0.7, 0.2]]),
        ]
        start, scales, path = map(placeholder, values)
        squared = ir.RV(ir.VMap(ir.Mul(), (0, 0)), scales, scales)
        covariance = ir.RV(ir.DiagMatrix(), squared)
        op = (
            ir.Scan(ir.MultiNormal(), 3, (None,))
            if scan
            else ir.VMap(ir.MultiNormal(), (None, None), 3)
        )
        output = ir.RV(ir.LogProb(op), path, start, covariance)

        def reference(start, scales, path):
            means = (
                np.concatenate([start[None], path[:-1]])
                if scan
                else np.broadcast_to(start, path.shape)
            )
            normal: Any = stats.multivariate_normal
            return sum(
                normal.logpdf(x, mean, np.diag(scales**2))
                for x, mean in zip(path, means, strict=True)
            )

        self.check_gradients(output, [start, scales, path], values, reference)

    @pytest.mark.parametrize("op,values,reference", fixed_testdata)
    def test_gradient_deterministic_fixed_case(self, op, values, reference):
        self.check_op(op, values, reference)

    @pytest.mark.parametrize("shape,indices", index_cases)
    def test_gradient_index(self, shape, indices):
        array = np.arange(np.prod(shape)).reshape(shape) / 10 - 0.3
        x = placeholder(array)
        output = ir.RV(ir.Index(), x, *map(constant, indices))
        expected = np.zeros(shape)
        expected[indices] = 1.0
        self.check_gradients(output, [x], [array], lambda a: a[indices], expected=[expected])

    def test_gradient_vmap_index_repeated_selections(self):
        array = np.array([0.1, -0.7, 0.3, 0.9])
        indices = np.array([2, 0, -2, 2])
        x = placeholder(array)
        selected = ir.RV(ir.VMap(ir.Index(), (None, 0)), x, constant(indices))
        output = ir.RV(ir.Sum(0), selected)
        self.check_gradients(
            output,
            [x],
            [array],
            lambda a: a[indices].sum(),
            expected=[np.array([1.0, 0.0, 3.0, 0.0])],
        )

    def test_gradient_concatenate_repeated_parent(self):
        value = np.array([[0.2, -0.3], [0.7, 1.1]])
        x = placeholder(value)
        output = ir.RV(ir.Concatenate(1), x, x)
        self.check_gradients(output, [x], [value], lambda x: np.concatenate([x, x], axis=1))

    def test_gradient_array_ops_composed_with_scan_and_vmap(self):
        # Each row is a softmax recurrence; join its path to itself, then sum over time.
        step = ir.Composite(2, [ir.VMap(ir.Add(), (0, 0)), ir.Softmax()], [[0, 1], [2]])
        scan = ir.Scan(step, 3, (0,))
        values = [np.array([[0.2, -0.4], [0.7, 0.1]]), np.arange(12).reshape(2, 3, 2) / 20 - 0.3]
        start, increments = map(placeholder, values)
        paths = ir.RV(ir.VMap(scan, (0, 0)), start, increments)
        joined = ir.RV(ir.Concatenate(1), paths, paths)
        output = ir.RV(ir.Sum(1), joined)

        def reference(start, increments):
            from scipy.special import softmax

            paths = []
            for row, updates in zip(start, increments, strict=True):
                path = []
                for update in updates:
                    row = softmax(row + update)
                    path.append(row)
                paths.append(path)
            return np.concatenate([paths, paths], axis=1).sum(axis=1)

        self.check_gradients(output, [start, increments], values, reference)
