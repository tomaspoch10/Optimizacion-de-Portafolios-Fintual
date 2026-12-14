"""Optimización de portafolios media-varianza (Markowitz).

Problema que se resuelve:

    maximizar    mu' w                       (retorno esperado anual)
    sujeto a     sqrt(w' Sigma w) <= risk_level   (volatilidad anual)
                 sum(w) = 1                  (todo el capital invertido)
                 0 <= w_i <= max_weight      (sin ventas cortas, tope por activo)

donde mu y Sigma se estiman con los retornos diarios y se anualizan con 252 días.
Sigma se estima con Ledoit-Wolf para que sea más estable que la covarianza muestral.
"""

import math
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from app.errors import InfeasibleError, InvalidInputError

TRADING_DAYS = 252
# Holgura numérica al comparar el riesgo mínimo con risk_level.
TOLERANCE = 1e-6
# Pesos menores a esto se consideran 0 (ruido numérico del solver).
WEIGHT_CUTOFF = 1e-6


@dataclass
class PortfolioResult:
    weights: dict[str, float]
    expected_return: float  # anual
    volatility: float  # anual


def estimate_inputs(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Retornos esperados y matriz de covarianza, ambos anualizados."""
    mu = returns.mean().to_numpy() * TRADING_DAYS
    sigma = LedoitWolf().fit(returns.to_numpy()).covariance_ * TRADING_DAYS
    return mu, sigma


def _risk_factor(sigma: np.ndarray) -> np.ndarray:
    """Matriz L tal que w' Sigma w = ||L' w||^2.

    Escribir el riesgo como una norma (en vez de w' Sigma w) hace que la restricción
    de volatilidad sea un cono de segundo orden, que los solvers resuelven de forma
    muy estable, y permite comparar directamente contra risk_level (no su cuadrado).
    """
    # Ledoit-Wolf entrega una matriz definida positiva; el pequeño "jitter" es solo
    # una protección numérica para activos casi idénticos.
    jitter = 1e-12 * np.eye(sigma.shape[0])
    return np.linalg.cholesky(sigma + jitter)


def _validate_params(n_assets: int, risk_level: float, max_weight: float) -> None:
    if not np.isfinite(risk_level) or risk_level <= 0:
        raise InvalidInputError("risk_level debe ser un número mayor que 0.")
    if not np.isfinite(max_weight) or not 0 < max_weight <= 1:
        raise InvalidInputError("max_weight debe estar en el rango (0, 1].")
    if n_assets * max_weight < 1 - TOLERANCE:
        raise InfeasibleError(
            f"Con {n_assets} activos y max_weight={max_weight} no se puede invertir el "
            f"100% del capital: se necesita max_weight >= {1 / n_assets:.4f} "
            f"o al menos {int(np.ceil(1 / max_weight))} activos."
        )


def _solve(problem: cp.Problem) -> None:
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        problem.solve()  # reintenta con el solver por defecto de cvxpy


def min_volatility(L: np.ndarray, max_weight: float) -> tuple[np.ndarray, float]:
    """Portafolio de mínima volatilidad que respeta los límites de peso."""
    n = L.shape[0]
    w = cp.Variable(n)
    risk = cp.norm(L.T @ w, 2)
    problem = cp.Problem(cp.Minimize(risk), [cp.sum(w) == 1, w >= 0, w <= max_weight])
    _solve(problem)
    if w.value is None:
        raise InfeasibleError("No se encontró ningún portafolio que respete max_weight.")
    return w.value, float(risk.value)


def optimize_portfolio(
    returns: pd.DataFrame, risk_level: float, max_weight: float
) -> PortfolioResult:
    """Portafolio de máximo retorno esperado con volatilidad anual <= risk_level."""
    tickers = list(returns.columns)
    n = len(tickers)
    _validate_params(n, risk_level, max_weight)

    mu, sigma = estimate_inputs(returns)
    L = _risk_factor(sigma)

    # 1) ¿Es alcanzable el riesgo pedido? Se compara contra el mínimo posible.
    _, min_vol = min_volatility(L, max_weight)
    if min_vol > risk_level + TOLERANCE:
        # Se redondea hacia arriba para que el valor sugerido siempre funcione.
        suggested = math.ceil(min_vol * 10_000) / 10_000
        raise InfeasibleError(
            f"risk_level={risk_level} es menor que la volatilidad anual mínima "
            f"alcanzable con estos activos y max_weight ({min_vol:.6f}). "
            f"Usa un risk_level de al menos {suggested:.4f}."
        )

    # 2) Máximo retorno esperado sin pasarse del riesgo pedido.
    w = cp.Variable(n)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_weight,
        cp.norm(L.T @ w, 2) <= risk_level,
    ]
    problem = cp.Problem(cp.Maximize(mu @ w), constraints)
    _solve(problem)

    if w.value is None or problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise InfeasibleError(
            f"El optimizador no encontró solución (estado: {problem.status})."
        )

    weights = _clean_weights(w.value, max_weight)
    return PortfolioResult(
        weights={t: float(x) for t, x in zip(tickers, weights)},
        expected_return=float(mu @ weights),
        volatility=float(np.sqrt(weights @ sigma @ weights)),
    )


def _clean_weights(raw: np.ndarray, max_weight: float) -> np.ndarray:
    """Quita el ruido numérico del solver: pesos ~0 pasan a 0 y la suma queda en 1."""
    w = np.clip(raw, 0, max_weight)
    w[w < WEIGHT_CUTOFF] = 0.0
    return w / w.sum()
