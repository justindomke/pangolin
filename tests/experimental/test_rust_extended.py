"""Graph sharing, array API, validation, and boundary cases for the covered Ops."""

from collections import namedtuple

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("_pangolin_rust")
from pangolin import ir, interface as pi
from pangolin.experimental import rust_backend as rust


def test_sampling_shared_nodes_seed_shapes_and_empty_outputs():
    x = pi.normal(1.1, 2.2)
    y = pi.normal(x, 1e-5)
    double = x + x
    values = rust.ancestor_sample_flat([x, y, double, x], key=19, size=1000)
    np.testing.assert_array_equal(values[2], 2 * values[0])
    np.testing.assert_array_equal(values[3], values[0])
    np.testing.assert_allclose(values[1], values[0], atol=5e-5)
    again = rust.ancestor_sample_flat([x, y, double, x], key=19, size=1000)
    for a, b in zip(values, again):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(values[0], rust.ancestor_sample_flat([x], key=20, size=1000)[0])
    assert rust.ancestor_sample_flat([], size=3) == []
    assert rust.ancestor_sample_flat([x], size=0)[0].shape == (0,)
    assert rust.ancestor_sample_flat([x])[0].shape == ()
    assert rust.ancestor_sample_flat([pi.constant([1, 2])], size=0)[0].shape == (0, 2)


def test_vector_and_matrix_input_pytrees_preserve_shapes():
    Pair = namedtuple("Pair", "vector matrix")
    x = pi.multi_normal([0.1, -0.2], np.eye(2))
    y = pi.wishart(4.1, np.eye(2))
    vars = {"values": Pair(x, y), "empty": []}
    point = {"values": Pair(np.array([0.3, 0.4]), np.array([[1.2, 0.1], [0.1, 1.4]])), "empty": []}
    value, gradient = rust.ancestor_value_and_grad(vars)(point)
    assert isinstance(gradient["values"], Pair)
    assert gradient["values"].vector.shape == (2,)
    assert gradient["values"].matrix.shape == (2, 2)
    assert gradient["empty"] == []
    np.testing.assert_allclose(gradient["values"].vector, [-0.2, -0.6])
    assert value == pytest.approx(rust.ancestor_log_prob(vars)(point))
    sampled = rust.ancestor_sample_flat([x, y], key=42, size=7)
    assert [a.shape for a in sampled] == [(7, 2), (7, 2, 2)]


def test_nested_composites_and_bijections():
    base = pi.composite(lambda m, s: pi.normal(m * m + 0.2, s))
    transformed = pi.composite(pi.tforms.exp(base))
    m = pi.normal(0, 1)
    y = transformed(m, 1.2)
    value, gradient = rust.ancestor_value_and_grad([m, y])([0.3, 2.1])
    mean = 0.3**2 + 0.2
    residual = np.log(2.1) - mean
    expected = stats.norm.logpdf(0.3) + stats.lognorm.logpdf(2.1, s=1.2, scale=np.exp(mean))
    assert value == pytest.approx(expected)
    np.testing.assert_allclose(
        gradient, [-0.3 + 0.6 * residual / 1.2**2, -(1 + residual / 1.2**2) / 2.1]
    )
    samples = rust.ancestor_sample_flat([y], key=42, size=100)
    assert np.all(samples[0] > 0)


@pytest.mark.parametrize(
    "rv,value,expected",
    [
        (pi.bernoulli(0), 0, 0.0),
        (pi.bernoulli(1), 1, 0.0),
        (pi.bernoulli(0), 1, -np.inf),
        (pi.bernoulli(0.5), 0.5, -np.inf),
        (pi.binomial(0, 0), 0, 0.0),
        (pi.binomial(4, 1), 4, 0.0),
        (pi.binomial(4, 0.2), 5, -np.inf),
        (pi.binomial(4, 0.2), 1.5, -np.inf),
        (pi.categorical([0, 1]), 0, -np.inf),
        (pi.categorical([0, 1]), 1, 0.0),
        (pi.categorical([0.3, 0.7]), -1, -np.inf),
        (pi.categorical([0.3, 0.7]), 2, -np.inf),
        (pi.uniform(0, 1), -0.1, -np.inf),
        (pi.uniform(0, 1), 0.3, 0.0),
        (pi.exponential(2), -1, -np.inf),
        (pi.exponential(2), 0, np.log(2)),
        (pi.gamma(1, 2), 0, np.log(2)),
        (pi.gamma(2, 2), -1, -np.inf),
        (pi.beta(1, 1), 0, 0.0),
        (pi.beta(1, 1), 1, 0.0),
        (pi.poisson(2), -1, -np.inf),
        (pi.poisson(2), 1.5, -np.inf),
        (pi.multinomial(0, [0, 1]), [0, 0], 0.0),
        (pi.multinomial(3, [0, 1]), [0, 3], 0.0),
        (pi.multinomial(3, [0, 1]), [1, 2], -np.inf),
        (pi.multinomial(3, [0.5, 0.5]), [1, 1], -np.inf),
    ],
)
def test_primitive_support_and_degenerate_probabilities(rv, value, expected):
    assert rust.ancestor_log_prob(rv)(np.asarray(value)) == pytest.approx(expected)


def test_discrete_samples_have_integer_dtype_and_valid_values():
    variables = [
        pi.bernoulli(0),
        pi.bernoulli(1),
        pi.binomial(4, 0.3),
        pi.categorical([0, 1]),
        pi.multinomial(7, [0.2, 0.3, 0.5]),
    ]
    values = rust.ancestor_sample_flat(variables, key=19, size=1000)
    assert all(v.dtype.kind == "i" for v in values)
    assert np.all(values[0] == 0) and np.all(values[1] == 1)
    assert np.all((values[2] >= 0) & (values[2] <= 4))
    assert np.all(values[3] == 1)
    np.testing.assert_array_equal(values[4].sum(axis=1), np.full(1000, 7))
    with pytest.raises(ValueError, match="continuous"):
        rust.ancestor_value_and_grad(variables)


def test_invalid_parameters_shapes_and_recovery():
    s = pi.normal(0, 1)
    x = pi.gamma(2, s)
    evaluate = rust.ancestor_value_and_grad([s, x])
    valid = evaluate([1.2, 0.7])
    for invalid in (0.0, -1.0):
        with pytest.raises(ValueError, match="parameters"):
            evaluate([invalid, 0.7])
    assert evaluate([1.2, 0.7]) == valid
    with pytest.raises(ValueError, match="shape"):
        rust.ancestor_log_prob(pi.multi_normal([0, 0], np.eye(2)))(np.array([1]))
    for bad in (pi.normal(0, -1), pi.binomial(2.5, 0.3), pi.categorical([0.2, 0.3])):
        with pytest.raises(ValueError, match="parameters"):
            rust.ancestor_sample_flat([bad])
    with pytest.raises(ValueError, match="positive-definite"):
        rust.ancestor_sample_flat([pi.multi_normal([0, 0], [[1, 2], [2, 1]])])
    with pytest.raises(ValueError, match="singular"):
        rust.ancestor_sample_flat([pi.inv([[1, 2], [2, 4]])])
    for size in (-1, True, 1.5):
        with pytest.raises(ValueError, match="size"):
            rust.ancestor_sample_flat([s], size=size)
    for seed in (-1, True, 1.5, 2**64):
        with pytest.raises(ValueError, match="seed"):
            rust.ancestor_sample_flat([s], key=seed)


def test_uncovered_ops_remain_unsupported():
    values = [
        pi.truncated(pi.beta, 0.2, 0.8)(2, 3),
    ]
    for rv in values:
        with pytest.raises(NotImplementedError):
            rust.ancestor_sample_flat([rv])


def test_native_evaluator_rejects_malformed_records():
    from _pangolin_rust import Evaluator

    for records, inputs, outputs, factors, corrections in [
        ([("Other", [], (), [])], [], [], [], []),
        ([("Add", [0, 0], (), [])], [], [], [], []),
        ([("Constant", [], (2,), [1.0])], [], [], [], []),
        ([("Input", [], (), [])], [], [], [], []),
        ([("Input", [], (), [])], [0, 0], [], [], []),
        ([("Constant", [], (), [1.0])], [0], [], [], []),
        ([("Constant", [], (), [1.0])], [], [1], [], []),
        ([("Constant", [], (), [1.0])], [], [], [0], []),
        ([("Constant", [], (1,), [1.0])], [], [], [], [0]),
        ([("Constant", [], (), [1.0]), ("Cholesky", [0], (), [])], [], [], [], []),
        ([("Constant", [], (), [1.0]), ("LogProb:Normal", [0], (), [])], [], [], [], []),
    ]:
        with pytest.raises(ValueError):
            Evaluator(records, inputs, outputs, factors, corrections)
