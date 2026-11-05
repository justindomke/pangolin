"""Apply the shared inference contract to the experimental Rust sampler."""

import pytest

pytest.importorskip("_pangolin_rust")

from pangolin.experimental.rust_backend import sample_flat
from pangolin.testing.inference import InferenceTests


class TestRustInference(InferenceTests):
    sample_flat = staticmethod(sample_flat)
