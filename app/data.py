"""Lectura y limpieza del CSV de retornos diarios.

Formato esperado: una fila por fecha y una columna por ticker (el header es el ticker).
La primera columna es la fecha. Los retornos van en decimales (0.01 = 1%).

    date,AAPL,MSFT,GOOG
    2024-01-02,0.0012,-0.0034,0.0051
    2024-01-03,-0.0021,0.0017,0.0008
"""

import io

import numpy as np
import pandas as pd

from app.errors import InvalidInputError

# Mínimo de días con datos completos para que las estimaciones tengan algún sentido.
MIN_OBSERVATIONS = 20


def parse_returns_csv(content: bytes) -> pd.DataFrame:
    """Convierte el contenido del CSV en un DataFrame limpio (fechas x tickers)."""
    if not content or not content.strip():
        raise InvalidInputError("El archivo CSV está vacío.")

    try:
        df = pd.read_csv(io.BytesIO(content), index_col=0)
    except Exception as exc:  # pandas lanza varios tipos de error según el problema
        raise InvalidInputError(f"No se pudo leer el CSV: {exc}") from exc

    if df.shape[1] == 0:
        raise InvalidInputError(
            "El CSV no tiene columnas de activos. Se espera: fecha,TICKER_1,TICKER_2,..."
        )

    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise InvalidInputError("El CSV tiene tickers repetidos en el header.")

    # Todo lo que no sea número (o sea infinito) pasa a NaN.
    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    # Columnas sin ningún dato numérico se descartan; luego, filas con algún hueco.
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="any")

    if df.shape[1] == 0:
        raise InvalidInputError("Ninguna columna del CSV contiene retornos numéricos.")
    if df.shape[0] < MIN_OBSERVATIONS:
        raise InvalidInputError(
            f"Hay {df.shape[0]} días con datos completos para todos los activos; "
            f"se necesitan al menos {MIN_OBSERVATIONS}."
        )
    # Heurística: un retorno diario típico es ~1% (0.01). Si la mediana de los valores
    # absolutos supera 0.2 (20% diario), casi seguro vienen en porcentaje (1.0 = 1%).
    if float(np.nanmedian(df.abs().to_numpy())) > 0.2:
        raise InvalidInputError(
            "Los retornos parecen venir en porcentaje (1.0 = 1%). "
            "Deben venir en decimales (0.01 = 1%)."
        )

    return df
