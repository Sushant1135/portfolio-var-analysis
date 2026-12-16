import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.portfolio import DEFAULT_WEIGHTS, generate_synthetic_returns  # noqa: E402


@pytest.fixture(scope="session")
def returns() -> pd.DataFrame:
    return generate_synthetic_returns(n_obs=1000, seed=7)


@pytest.fixture
def weights():
    return np.array(DEFAULT_WEIGHTS)


@pytest.fixture
def cov2():
    """Two assets, vols 20% / 10%, correlation 0.3 (daily-style numbers, easy to verify by hand)."""
    return np.array([[0.04, 0.006], [0.006, 0.01]])
