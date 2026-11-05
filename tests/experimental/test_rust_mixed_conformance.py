"""Apply the shared continuous and discrete inference contract to the mixed driver."""

import pytest

pytest.importorskip("_pangolin_rust")
from pangolin.experimental.rust_mixed import sample_flat
from pangolin.testing.inference import InferenceTests


class TestRustMixedInference(InferenceTests):
    sample_flat = staticmethod(sample_flat)
    supports_discrete = True
