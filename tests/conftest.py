import numpy as np
import pytest

from inkwell.synth import PenConfig, SyntheticPen


@pytest.fixture
def clean_pen():
    """A pen with a perfect link, so transport effects do not confound a test."""
    return SyntheticPen(PenConfig(drop_rate=0.0), seed=17)


@pytest.fixture
def rng():
    return np.random.default_rng(20240117)
