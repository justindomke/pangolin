"""The shared backend suite, including container, bijection, and gradient tests."""

import numpy as np
import pytest

pytest.importorskip("_pangolin_rust")
from pangolin.testing.backends import BackendTests, TransformationTests, GradientTests
from pangolin.testing.backends.vmap_tests import VmapTests
from pangolin.testing.backends.scan_tests import ScanTests
from pangolin.testing.backends.truncated_tests import TruncatedTests
from pangolin.experimental import rust_backend
from pangolin import ir


class TestRust(
    BackendTests, TransformationTests, VmapTests, ScanTests, TruncatedTests, GradientTests
):
    ancestor_sample_flat = staticmethod(rust_backend.ancestor_sample_flat)
    ancestor_log_prob_flat = staticmethod(rust_backend.ancestor_log_prob_flat)
    value_and_grad = staticmethod(rust_backend.value_and_grad)
    cast = staticmethod(np.asarray)
    _ops_without_cdf_support = frozenset(
        {
            ir.Dirichlet,
            ir.Multinomial,
            ir.MultiNormal,
            ir.Wishart,
        }
    )
    _ops_without_quantile_support = frozenset(
        {
            ir.NormalPrec,
            ir.Lognormal,
            ir.Cauchy,
            ir.Bernoulli,
            ir.BernoulliLogit,
            ir.Binomial,
            ir.Categorical,
            ir.BetaBinomial,
            ir.Gamma,
            ir.Poisson,
            ir.StudentT,
            ir.Dirichlet,
            ir.Multinomial,
            ir.MultiNormal,
            ir.Wishart,
            ir.Beta,
        }
    )
