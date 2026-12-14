from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_returns.csv"


@pytest.fixture
def sample_csv_bytes() -> bytes:
    return SAMPLE_CSV.read_bytes()


def make_returns(n_assets: int = 10, n_days: int = 300, seed: int = 0) -> pd.DataFrame:
    """Retornos sintéticos con volatilidades y retornos esperados crecientes."""
    rng = np.random.default_rng(seed)
    vols = np.linspace(0.05, 0.40, n_assets) / np.sqrt(252)
    drifts = np.linspace(0.02, 0.20, n_assets) / 252
    data = rng.normal(drifts, vols, size=(n_days, n_assets))
    dates = pd.bdate_range("2024-01-01", periods=n_days).strftime("%Y-%m-%d")
    return pd.DataFrame(data, index=dates, columns=[f"T{i}" for i in range(n_assets)])


@pytest.fixture
def returns() -> pd.DataFrame:
    return make_returns()
