"""Concrete distribution cases using the shared distribution tests' sampling rules."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import random
from typing import Any

import numpy as np
import scipy.special
from scipy import stats

from pangolin import ir
from pangolin.ir import (
    Normal,
    NormalPrec,
    Lognormal,
    Cauchy,
    Bernoulli,
    BernoulliLogit,
    Beta,
    Binomial,
    Categorical,
    Uniform,
    BetaBinomial,
    Exponential,
    Gamma,
    Poisson,
    StudentT,
    Dirichlet,
    Multinomial,
    MultiNormal,
    Wishart,
)


@dataclass(init=False)
class DistributionCase:
    """An Op, concrete parents and evaluation value, and a reference factory.

    Omitting value draws it from the reference distribution.
    Each perturbation is a list matching all parents. Omitting perturbations
    generates coordinate directions; an empty list skips parent gradients.
    value_perturbations similarly specifies directions for the evaluation value.
    Either can be a function of the parents or evaluation value, respectively.
    Both are stored as concrete lists.
    Optional mean, std, and cov functions accept the parents; otherwise the
    reference distribution supplies them. Unavailable or nonfinite results are None.
    Optional log_prob, cdf, and quantile functions accept the evaluation value or
    probability followed by parents; defaults use reference logpdf/logpmf, cdf, and ppf.
    """

    op: ir.Op
    reference: Callable[..., Any]
    parents: list[ir.ArrayLike]
    value: ir.ArrayLike
    perturbations: list[list[ir.ArrayLike]]
    value_perturbations: list[ir.ArrayLike]
    mean_fun: Callable[..., ir.ArrayLike | None] | None
    std_fun: Callable[..., ir.ArrayLike | None] | None
    cov_fun: Callable[..., ir.ArrayLike | None] | None
    log_prob_fun: Callable[..., ir.ArrayLike] | None
    cdf_fun: Callable[..., ir.ArrayLike] | None
    quantile_fun: Callable[..., ir.ArrayLike] | None

    def __str__(self) -> str:
        return str(self.op)

    def __init__(
        self,
        op: ir.Op,
        reference: Callable[..., Any],
        parents: list[ir.ArrayLike],
        value: ir.ArrayLike | None = None,
        perturbations: (
            list[list[ir.ArrayLike]]
            | Callable[[list[ir.ArrayLike]], list[list[ir.ArrayLike]]]
            | None
        ) = None,
        value_perturbations: (
            list[ir.ArrayLike] | Callable[[ir.ArrayLike], list[ir.ArrayLike]] | None
        ) = None,
        *,
        mean: Callable[..., ir.ArrayLike | None] | None = None,
        std: Callable[..., ir.ArrayLike | None] | None = None,
        cov: Callable[..., ir.ArrayLike | None] | None = None,
        log_prob: Callable[..., ir.ArrayLike] | None = None,
        cdf: Callable[..., ir.ArrayLike] | None = None,
        quantile: Callable[..., ir.ArrayLike] | None = None,
    ):
        if value is None:
            sample = np.asarray(reference(*parents).rvs())
            # SciPy returns a (1, dims) array for a single Dirichlet draw.
            if sample.ndim > 1 and sample.shape[0] == 1:
                sample = sample[0]
            self.value = sample
        else:
            self.value = value
        self.op = op
        self.reference = reference
        self.parents = parents
        self.mean_fun = mean
        self.std_fun = std
        self.cov_fun = cov
        self.log_prob_fun = log_prob
        self.cdf_fun = cdf
        self.quantile_fun = quantile
        if perturbations is None:
            perturbations = coordinate_perturbations(parents)
        self.perturbations = perturbations(parents) if callable(perturbations) else perturbations
        if value_perturbations is None:
            if op.discrete:
                value_perturbations = []
            elif np.ndim(self.value) == 0:
                lo, hi = reference(*parents).support()
                value_perturbations = [min(1.0, self.value - lo, hi - self.value)]
            else:
                value_perturbations = [d[0] for d in coordinate_perturbations([self.value])]
        self.value_perturbations = (
            value_perturbations(self.value)
            if callable(value_perturbations)
            else value_perturbations
        )

    def distribution(self, *parents: ir.ArrayLike) -> Any:
        """Construct the reference distribution with supplied or stored parents."""
        # SciPy Wishart requires a Python scalar for degrees of freedom.
        parameters = [
            np.asarray(p).item() if np.ndim(p) == 0 else p for p in (parents or self.parents)
        ]
        return self.reference(*parameters)

    def statistic(
        self, name: str, override: Callable[..., ir.ArrayLike | None] | None
    ) -> ir.ArrayLike | None:
        """Read a reference statistic or override, returning None unless finite."""
        if override is None:
            value = getattr(self.distribution(), name, None)
            if callable(value):
                value = value()
        else:
            value = override(*self.parents)
        if value is None:
            return None
        result = np.asarray(value)
        return result if np.all(np.isfinite(result)) else None

    def mean(self) -> ir.ArrayLike | None:
        """Return the reference mean, or None when unavailable or nonfinite."""
        return self.statistic("mean", self.mean_fun)

    def std(self) -> ir.ArrayLike | None:
        """Return the reference standard deviation, or None when unavailable or nonfinite."""
        return self.statistic("std", self.std_fun)

    def cov(self) -> ir.ArrayLike | None:
        """Return the reference covariance, or None when unavailable or nonfinite."""
        return self.statistic("cov", self.cov_fun)

    def log_prob(self, value: ir.ArrayLike | None = None, *parents: ir.ArrayLike) -> ir.ArrayLike:
        """Evaluate log probability using supplied or stored values and parents."""
        value = self.value if value is None else value
        parameters = parents or self.parents
        if self.log_prob_fun is not None:
            return self.log_prob_fun(value, *parameters)
        distribution = self.distribution(*parameters)
        return distribution.logpmf(value) if self.op.discrete else distribution.logpdf(value)

    def cdf(self, value: ir.ArrayLike | None = None, *parents: ir.ArrayLike) -> ir.ArrayLike:
        """Evaluate the reference CDF using supplied or stored values and parents."""
        value = self.value if value is None else value
        parameters = parents or self.parents
        if self.cdf_fun is not None:
            return self.cdf_fun(value, *parameters)
        return self.distribution(*parameters).cdf(value)

    def quantile(self, probability: ir.ArrayLike, *parents: ir.ArrayLike) -> ir.ArrayLike:
        """Evaluate a reference quantile; at zero use its one-sided limit."""
        parameters = parents or self.parents
        if self.quantile_fun is not None:
            return self.quantile_fun(probability, *parameters)
        distribution = self.distribution(*parameters)
        value = distribution.ppf(probability)
        if self.op.discrete:
            # SciPy ppf(0) returns one below the lower support bound.
            value = np.where(np.asarray(probability) == 0, distribution.support()[0], value)
        return value


def coordinate_perturbations(values) -> list[list[ir.ArrayLike]]:
    """Return coordinate directions as joint perturbations of all values."""
    result = []
    for k, value in enumerate(values):
        for index in np.ndindex(np.shape(value)):
            direction = [np.zeros_like(v, dtype=float) for v in values]
            direction[k][index] = 1
            result.append(direction)
    return result


def simplex_perturbations(value) -> list[ir.ArrayLike]:
    """Return sum-zero directions scaled to stay near the supplied simplex point."""
    result = []
    for i in range(len(value) - 1):
        direction = np.zeros_like(value, dtype=float)
        scale = min(value[i], value[-1])
        direction[i], direction[-1] = scale, -scale
        result.append(direction)
    return result


def symmetric_perturbations(value) -> list[ir.ArrayLike]:
    """Return symmetric directions scaled by the distance to singularity."""
    scale = min(1.0, float(np.linalg.eigvalsh(value).min()))
    result = []
    for i in range(len(value)):
        for j in range(i + 1):
            direction = np.zeros_like(value, dtype=float)
            direction[i, j] = direction[j, i] = scale
            result.append(direction)
    return result


def rands_from_ranges(ranges):
    dims = np.random.choice([2, 5, 10])  # for matrices / vectors
    out = []
    for domain in ranges:
        if domain == "real":
            new = np.random.randn()
        elif domain == "positive":
            new = 0.1 + np.abs(np.random.randn())
        elif domain == "vector":
            new = np.random.randn(dims)
        elif domain == "matrix":
            new = np.random.randn(dims, dims)
        elif domain == "positive-definite":
            factor = np.random.randn(dims, dims)
            new = factor @ factor.T
        elif isinstance(domain, set):
            new = random.choice(tuple(domain))
        elif isinstance(domain, tuple):
            lo, hi = domain
            new = lo + np.random.rand() * (hi - lo)
        elif domain == "simplex":
            scores = np.random.randn(dims)
            new = np.exp(scores - scipy.special.logsumexp(scores))
        elif domain == "positive-vector":
            new = 0.1 + np.abs(np.random.randn(dims))
        else:
            raise NotImplementedError()
        out.append(new)
    return out


def make_cases() -> Iterator[DistributionCase]:
    """Draw one case per distribution using the existing parameter ranges."""
    yield DistributionCase(Normal(), stats.norm, rands_from_ranges(["real", "positive"]))
    yield DistributionCase(
        NormalPrec(),
        lambda a, b: stats.norm(a, 1 / np.sqrt(b)),
        rands_from_ranges(["real", (0.1, 10.0)]),
    )
    yield DistributionCase(
        Lognormal(),
        lambda a, b: stats.lognorm(s=b, scale=np.exp(a)),
        rands_from_ranges(["real", "positive"]),
    )
    yield DistributionCase(Cauchy(), stats.cauchy, rands_from_ranges(["real", "positive"]))
    yield DistributionCase(Bernoulli(), stats.bernoulli, rands_from_ranges([(0, 1)]))
    yield DistributionCase(
        BernoulliLogit(),
        lambda a: stats.bernoulli(1 / (1 + np.exp(-a))),
        rands_from_ranges(["real"]),
    )
    yield DistributionCase(Beta(), stats.beta, rands_from_ranges(["positive", "positive"]))
    yield DistributionCase(
        Binomial(),
        stats.binom,
        rands_from_ranges([{1, 2, 5, 10}, (0, 1)]),
        perturbations=[[0, 1]],
    )
    yield DistributionCase(
        Categorical(),
        lambda p: stats.rv_discrete(name="categorical", values=(np.arange(len(p)), p)),
        rands_from_ranges(["simplex"]),
        perturbations=lambda p: [[d] for d in simplex_perturbations(p[0])],
    )
    yield DistributionCase(
        Uniform(),
        lambda a, b: stats.uniform(a, b - a),
        rands_from_ranges([(0, 0.75), (0.75, 1.5)]),
    )
    yield DistributionCase(
        BetaBinomial(),
        stats.betabinom,
        rands_from_ranges([{1, 2, 5, 10}, "positive", "positive"]),
        perturbations=[[0, 1, 0], [0, 0, 1]],
    )
    yield DistributionCase(
        Exponential(),
        lambda inv_scale: stats.expon(scale=1 / inv_scale),
        rands_from_ranges(["positive"]),
    )
    yield DistributionCase(
        Gamma(),
        lambda a, b: stats.gamma(a=a, loc=0, scale=1 / b),
        rands_from_ranges(["positive", "positive"]),
    )
    yield DistributionCase(Poisson(), stats.poisson, rands_from_ranges(["positive"]))
    yield DistributionCase(
        StudentT(),
        stats.t,
        rands_from_ranges([{1.5, 2, 5}, "real", "positive"]),
    )
    yield DistributionCase(
        Dirichlet(),
        stats.dirichlet,
        rands_from_ranges(["positive-vector"]),
        value_perturbations=simplex_perturbations,
    )
    yield DistributionCase(
        Multinomial(),
        stats.multinomial,
        rands_from_ranges([{1, 2, 5, 10}, "simplex"]),
        perturbations=lambda p: [[0, d] for d in simplex_perturbations(p[1])],
    )
    yield DistributionCase(
        MultiNormal(),
        stats.multivariate_normal,
        rands_from_ranges(["vector", "positive-definite"]),
        perturbations=lambda p: [
            [d[0], np.zeros_like(p[1])] for d in coordinate_perturbations([p[0]])
        ]
        + [[np.zeros_like(p[0]), d] for d in symmetric_perturbations(p[1])],
    )
    yield DistributionCase(
        Wishart(),
        stats.wishart,
        rands_from_ranges([(10.1, 20.0), "positive-definite"]),
        perturbations=lambda p: [[1, np.zeros_like(p[1])]]
        + [[0, d] for d in symmetric_perturbations(p[1])],
        value_perturbations=symmetric_perturbations,
    )


# Reuse the same concrete inputs across test groups and backends.
cases = list(make_cases())
