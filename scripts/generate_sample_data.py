"""Genera data/sample_returns.csv: retornos diarios SINTÉTICOS para probar el servicio.

Los datos no son reales. Se simulan con un modelo de un factor (mercado + ruido propio)
para que los activos tengan volatilidades y correlaciones distintas y realistas.

Uso:  python scripts/generate_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_DAYS = 504  # ~2 años hábiles
TRADING_DAYS = 252

# (ticker, retorno anual esperado, volatilidad anual, beta al mercado)
ASSETS = [
    ("ASSET_01", 0.03, 0.04, 0.05),
    ("ASSET_02", 0.04, 0.06, 0.10),
    ("ASSET_03", 0.05, 0.08, 0.30),
    ("ASSET_04", 0.06, 0.12, 0.60),
    ("ASSET_05", 0.07, 0.15, 0.80),
    ("ASSET_06", 0.08, 0.18, 0.90),
    ("ASSET_07", 0.09, 0.20, 1.00),
    ("ASSET_08", 0.10, 0.24, 1.10),
    ("ASSET_09", 0.11, 0.28, 1.20),
    ("ASSET_10", 0.12, 0.32, 1.30),
    ("ASSET_11", 0.13, 0.38, 1.40),
    ("ASSET_12", 0.15, 0.45, 1.50),
]
MARKET_VOL = 0.16


def main() -> None:
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2023-01-02", periods=N_DAYS)
    market = rng.normal(0, MARKET_VOL / np.sqrt(TRADING_DAYS), N_DAYS)

    columns = {}
    for ticker, ret, vol, beta in ASSETS:
        # La parte propia completa la volatilidad total que no explica el mercado.
        idio_vol = np.sqrt(max(vol**2 - (beta * MARKET_VOL) ** 2, (0.2 * vol) ** 2))
        noise = rng.normal(0, idio_vol / np.sqrt(TRADING_DAYS), N_DAYS)
        columns[ticker] = ret / TRADING_DAYS + beta * market + noise

    df = pd.DataFrame(columns, index=dates.strftime("%Y-%m-%d"))
    df.index.name = "date"

    out = Path(__file__).resolve().parent.parent / "data" / "sample_returns.csv"
    out.parent.mkdir(exist_ok=True)
    df.round(6).to_csv(out)
    print(f"Escrito {out} ({df.shape[0]} días x {df.shape[1]} activos)")


if __name__ == "__main__":
    main()
