"""Numerical and boundary tests for the optional Rust evaluator."""

from collections import namedtuple

import jax
import numpy as np
import pytest

pytest.importorskip("_pangolin_rust")

from pangolin import interface as pi, ir, jax_backend
from pangolin.experimental import rust_backend as rust


def test_normal_analytic_and_repeated_evaluations():
    x = pi.normal(1.1, 2.2)
    logp = rust.ancestor_log_prob(x)
    evaluate = rust.ancestor_value_and_grad(x)
    for value in (0.3, -2.0, 4.0, 0.3):
        expected = -0.5 * ((value - 1.1) / 2.2) ** 2 - np.log(2.2 * np.sqrt(2 * np.pi))
        actual, gradient = evaluate(value)
        assert actual == pytest.approx(expected, abs=1e-14)
        assert logp(value) == actual
        assert gradient == pytest.approx(-(value - 1.1) / 2.2**2, abs=1e-14)


def test_hierarchy_and_shared_expressions_match_jax_and_finite_differences():
    x = pi.normal(0, 1)
    s = pi.normal(0.2, 0.7)
    shared = x * x + x
    scale = pi.exp(s) + 0.3
    mean = (shared - pi.log(scale)) / scale
    y = pi.normal(mean, scale)
    z = pi.normal(shared + y, scale * scale)
    # Deliberately supply inputs in a different order than the graph traversal.
    variables = [z, s, x, y]
    evaluate = rust.ancestor_value_and_grad(variables)
    logp = rust.ancestor_log_prob(variables)
    with jax.enable_x64(True):
        reference = jax.value_and_grad(jax_backend.ancestor_log_prob(variables))
        for values in ([0.4, -0.3, 0.5, 0.8], [-1.0, 0.4, -0.6, 0.1]):
            actual, gradients = evaluate(values)
            expected, expected_gradients = reference(values)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(gradients, expected_gradients, rtol=1e-12, atol=1e-12)
            numerical = []
            for i in range(len(values)):
                plus, minus = list(values), list(values)
                plus[i] += 1e-5
                minus[i] -= 1e-5
                numerical.append((logp(plus) - logp(minus)) / 2e-5)
            np.testing.assert_allclose(gradients, numerical, rtol=1e-8, atol=1e-8)


def test_pytrees_and_empty_trees():
    Pair = namedtuple("Pair", "a b")
    x, y = pi.normal(0, 1), pi.normal(0, 2)
    variables = {"nested": Pair([y], {"x": x}), "empty": ()}
    values = {"nested": Pair([np.array(0.4)], {"x": 0.2}), "empty": ()}
    logp, gradient = rust.ancestor_value_and_grad(variables)(values)
    assert isinstance(gradient["nested"], Pair)
    assert gradient == {"nested": Pair([-0.1], {"x": -0.2}), "empty": ()}
    assert logp == rust.ancestor_log_prob(variables)(values)
    for tree in ([], {}, ([], {})):
        assert rust.ancestor_log_prob(tree)(tree) == 0.0
        assert rust.ancestor_value_and_grad(tree)(tree) == (0.0, tree)


def test_shared_parents_accumulate_and_random_nodes_are_not_duplicated():
    x = pi.normal(0, 1)
    y = pi.normal(x + x, 1)
    z = pi.normal(x, 1)
    _, gradient = rust.ancestor_value_and_grad([x, y, z])([0.5, 1.3, -0.2])
    np.testing.assert_allclose(gradient, [-0.5 + 2 * 0.3 - 0.7, -0.3, 0.7])


def test_long_chain_does_not_recurse_in_python():
    x = pi.normal(0, 1)
    mean = x
    for _ in range(5000):
        mean = mean + 0.001
    y = pi.normal(mean, 1)
    logp, gradient = rust.ancestor_value_and_grad([x, y])([0.2, 5.4])
    np.testing.assert_allclose(logp, -np.log(2 * np.pi) - 0.04, atol=1e-11)
    np.testing.assert_allclose(gradient, [0.0, -0.2], atol=1e-11)


def test_invalid_graphs_and_values():
    x = pi.normal(0, 1)
    y = pi.normal(x, 1)
    for factory in (rust.ancestor_log_prob, rust.ancestor_value_and_grad):
        with pytest.raises(ValueError, match="upstream"):
            factory(y)
        with pytest.raises(ValueError, match="distinct"):
            factory([x, x])
        with pytest.raises(ValueError, match="random"):
            factory(pi.constant(1))
        with pytest.raises(TypeError, match="PyTree"):
            factory([x, None])
        fun = factory({"x": x})
        with pytest.raises(ValueError, match="structure"):
            fun([0.3])
        with pytest.raises(ValueError, match="scalar"):
            fun({"x": np.array([0.3])})
        for value in ("1", 1j, True):
            with pytest.raises(TypeError, match="real numeric"):
                fun({"x": value})
        for value in (np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError, match="finite"):
                fun({"x": value})


def test_invalid_domains_and_recovery_after_error():
    s = pi.normal(0, 1)
    y = pi.normal(0, s)
    fun = rust.ancestor_value_and_grad([s, y])
    valid = fun([1.0, 0.3])
    for scale in (0.0, -1.0):
        with pytest.raises(ValueError, match="scale"):
            fun([scale, 0.3])
    assert fun([1.0, 0.3]) == valid
    for expression in (pi.log(s), 1 / s, pi.exp(s)):
        f = rust.ancestor_log_prob([s, pi.normal(expression, 1)])
        with pytest.raises(ValueError, match="Non-finite"):
            f([0.0 if expression.op != ir.Exp() else 1000.0, 0.0])


def test_native_constructor_validates_instructions():
    from _pangolin_rust import Plan

    for records, inputs in [
        ([("Other", [], 0.0)], []),
        ([("Add", [0, 0], 0.0)], []),
        ([("Constant", [], 0.0)], [0]),
        ([("Constant", [], np.inf)], []),
        ([("Constant", [], 1.0), ("Normal", [0, 0], 0.0)], []),
        ([("Constant", [], 1.0), ("Normal", [0, 0], 0.0)], [1, 1]),
    ]:
        with pytest.raises(ValueError):
            Plan(records, inputs)
    plan = Plan([("Constant", [], 1.0), ("Normal", [0, 0], 0.0)], [1])
    with pytest.raises(ValueError, match="number"):
        plan.log_prob([])


def test_native_benchmark_loop_matches_repeated_public_evaluations():
    x = pi.normal(0, 1)
    s = pi.normal(0, 1)
    y = pi.normal(x * x, pi.exp(s))
    variables = [x, s, y]
    plan, _ = rust._prepare(variables)
    evaluate = rust.ancestor_value_and_grad(variables)
    for steps in (0, 1, 7, 1000):
        expected = np.array([0.3, -0.2, 0.7])
        total = 0.0
        for _ in range(steps):
            value, gradient = evaluate(expected.tolist())
            total += value
            expected += 1e-5 * np.array(gradient)
        actual, actual_total = plan.benchmark_evaluations([0.3, -0.2, 0.7], steps, 1e-5)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        assert actual_total == pytest.approx(total, rel=1e-12, abs=1e-12)
