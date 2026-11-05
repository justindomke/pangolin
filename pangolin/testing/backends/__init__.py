from .deterministic_tests import DeterministicTests
from .distribution_tests import DistributionTests
from .composite_tests import CompositeTests
from .transformation_tests import TransformationTests
from .gradient_tests import GradientTests
from .vjp_tests import VJPTests


class BackendTests(DeterministicTests, DistributionTests, CompositeTests):
    """Reusable conformance tests for backend sampling and log-probability evaluation.

    To use, define a subclass whose name starts with "Test" and supply ``ancestor_sample_flat``
    and ``ancestor_log_prob_flat`` as ``staticmethod`` callbacks. Override ``cast`` with another
    ``staticmethod`` if needed.

    The callbacks have the following signatures (``Array`` and ``Scalar`` denote backend values)::

        ancestor_sample_flat(
            vars: Sequence[RV], key: object | None = None, *, size: int | None = None
        ) -> Sequence[Array]

        ancestor_log_prob_flat(vars: Sequence[RV], vals: Sequence[Array]) -> Scalar

        cast(value: ArrayLike) -> Array

    Sampling returns one array per requested RV, with shape ``rv.shape`` or
    ``(size, *rv.shape)`` when ``size`` is supplied. The key type is backend-specific;
    tests may omit it or pass ``None``. Log probability returns one scalar, with required
    random ancestors included in ``vars`` and shared ancestor factors counted once.
    CDF, Quantile, and LogProb RVs are evaluated through ``ancestor_sample_flat``.
    Explicit LogProb Ops and ``ancestor_log_prob_flat`` are tested separately.
    The distribution Op tests also check supported VJPs against reference finite differences.

    The optional ``GradientTests`` group additionally requires::

        value_and_grad(
            output: RV, inputs: Sequence[RV], input_values: Sequence[Array]
        ) -> tuple[Scalar, Sequence[Array]]

    Inputs are distinct RVs forming a boundary: their Ops and ancestors are ignored.
    Remaining operations must be deterministic and the output scalar. Gradient shapes
    and order match inputs, with zeros for unused inputs. Tests use floating values in
    the supplied coordinates, without unconstraining; distribution tests explicitly
    construct ``LogProb`` nodes. Values must match input shapes.

    Attributes
    ----------
    ancestor_sample_flat
        Callback that evaluates or samples a flat list of RVs using a random key and returns
        their values. The tests also pass ``None`` as the key.
    ancestor_log_prob_flat
        Callback taking a flat list of RVs and their values and returning their joint log
        probability, including the required ancestor factors.
    cast
        Callback for converting values to the backend's array representation. Defaults to the
        identity function.
    _ops_without_sampling_support
        Immutable set of random Op classes the backend cannot sample. Tests that explicitly
        require sampling those Ops are skipped.
    _ops_without_log_prob_support
        Immutable set of random Op classes whose log probabilities the backend cannot evaluate.
        The corresponding primitive LogProb Op and ancestor-log-probability tests are skipped.
    _ops_without_cdf_support
        Immutable set of random Op classes whose CDFs the backend cannot evaluate.
        The corresponding primitive CDF tests are skipped.
    _ops_without_quantile_support
        Immutable set of random Op classes whose quantiles the backend cannot evaluate.
        The corresponding primitive quantile tests are skipped.
    _ops_without_eval_support
        Immutable set of deterministic Op classes the backend cannot evaluate. The primitive
        LogProb, CDF, and quantile tests consult this for backends that lack the entire operation.
        Including ``VJP`` disables their derivative checks while retaining value checks.
    _ops_without_vjp_support
        Immutable set of individual ``VJP`` Ops whose derivatives the backend cannot evaluate.
        Perturbations involving those inputs are omitted; other derivatives are still checked.

    Notes
    -----
    All unsupported-Op sets default to empty. Override them on a backend's test subclass
    using classes, not Op instances, for example
    ``_ops_without_sampling_support = frozenset({ir.Bernoulli})``.
    These settings are consulted explicitly by individual tests; they do not automatically skip
    every model containing an unsupported Op. Defaults are defined once in ``BackendTestBase``
    and are also inherited by individual test groups.
    ``TransformationTests`` is a separate group that a backend can additionally inherit.
    ``VJPTests`` separately checks explicit higher-order VJP compositions using only
    ``ancestor_sample_flat``; it does not require the numerical gradient callback.
    """
