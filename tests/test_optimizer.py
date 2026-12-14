import numpy as np
import pytest

from app.errors import InfeasibleError, InvalidInputError
from app.optimizer import estimate_inputs, optimize_portfolio


def portfolio_vol(returns, weights: dict) -> float:
    _, sigma = estimate_inputs(returns)
    w = np.array([weights[t] for t in returns.columns])
    return float(np.sqrt(w @ sigma @ w))


@pytest.mark.parametrize("risk_level", [0.08, 0.12, 0.20, 1.0])
@pytest.mark.parametrize("max_weight", [0.15, 0.3, 1.0])
def test_respeta_todas_las_restricciones(returns, risk_level, max_weight):
    result = optimize_portfolio(returns, risk_level, max_weight)
    w = np.array(list(result.weights.values()))

    assert set(result.weights) == set(returns.columns)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= 0).all()
    assert (w <= max_weight + 1e-6).all()
    assert portfolio_vol(returns, result.weights) <= risk_level + 1e-4


def test_mas_riesgo_permitido_nunca_da_menos_retorno(returns):
    retornos = [
        optimize_portfolio(returns, r, 0.3).expected_return for r in (0.08, 0.12, 0.16, 0.25)
    ]
    assert retornos == sorted(retornos)


def test_sin_limite_de_riesgo_va_al_activo_de_mayor_retorno(returns):
    result = optimize_portfolio(returns, risk_level=10.0, max_weight=1.0)
    mu, _ = estimate_inputs(returns)
    best = returns.columns[int(np.argmax(mu))]
    assert result.weights[best] == pytest.approx(1.0, abs=1e-4)


def test_riesgo_imposible_da_error_con_el_minimo_sugerido(returns):
    with pytest.raises(InfeasibleError, match="volatilidad anual mínima"):
        optimize_portfolio(returns, risk_level=0.001, max_weight=1.0)


def test_valor_sugerido_en_el_error_funciona(returns):
    with pytest.raises(InfeasibleError) as exc:
        optimize_portfolio(returns, risk_level=0.001, max_weight=0.15)
    suggested = float(str(exc.value).rsplit(" ", 1)[-1].rstrip("."))
    result = optimize_portfolio(returns, risk_level=suggested, max_weight=0.15)
    assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-6)


def test_max_weight_demasiado_bajo_para_la_cantidad_de_activos(returns):
    # 10 activos x 0.05 = 50%: imposible invertir el 100%
    with pytest.raises(InfeasibleError, match="100% del capital"):
        optimize_portfolio(returns, risk_level=1.0, max_weight=0.05)


@pytest.mark.parametrize("risk_level,max_weight", [(0, 0.2), (-1, 0.2), (1, 0), (1, 1.5)])
def test_parametros_fuera_de_rango(returns, risk_level, max_weight):
    with pytest.raises(InvalidInputError):
        optimize_portfolio(returns, risk_level, max_weight)
