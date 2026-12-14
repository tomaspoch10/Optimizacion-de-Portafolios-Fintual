import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import make_returns

client = TestClient(app)


def post(csv: bytes, risk_level="1.0", max_weight="0.15"):
    return client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", csv, "text/csv")},
        data={"risk_level": risk_level, "max_weight": max_weight},
    )


def test_raiz_sirve_la_interfaz_web():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "/optimize-portfolio" in response.text


def test_csv_de_ejemplo_se_puede_descargar(sample_csv_bytes):
    response = client.get("/sample-returns.csv")
    assert response.status_code == 200
    assert response.content == sample_csv_bytes


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_request_del_enunciado(sample_csv_bytes):
    response = post(sample_csv_bytes, "1.0", "0.15")
    assert response.status_code == 200

    body = response.json()
    assert list(body) == ["optimal_portfolio"]
    weights = body["optimal_portfolio"]
    assert len(weights) == 12
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert all(0 <= w <= 0.15 + 1e-6 for w in weights.values())


def test_riesgo_imposible_da_422(sample_csv_bytes):
    response = post(sample_csv_bytes, "0.01", "0.15")
    assert response.status_code == 422
    assert "volatilidad anual mínima" in response.json()["detail"]


def test_parametro_no_numerico_da_422(sample_csv_bytes):
    assert post(sample_csv_bytes, "alto", "0.15").status_code == 422


def test_falta_el_archivo():
    response = client.post(
        "/optimize-portfolio", data={"risk_level": "1.0", "max_weight": "0.15"}
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "csv,mensaje",
    [
        (b"", "vacío"),
        (b"date\n2024-01-01\n", "columnas"),
        (b"date,A,B\n2024-01-01,x,y\n", "numéricos"),
        (b"date,A,B\n2024-01-01,0.01,0.02\n", "al menos"),
    ],
)
def test_csv_invalidos(csv, mensaje):
    response = post(csv)
    assert response.status_code == 422
    assert mensaje in response.json()["detail"]


def test_retornos_en_porcentaje_se_rechazan():
    csv = (make_returns() * 100).to_csv(index_label="date").encode()
    response = post(csv)
    assert response.status_code == 422
    assert "porcentaje" in response.json()["detail"]


def test_filas_incompletas_se_descartan():
    df = make_returns()
    df.iloc[:5, 0] = None  # huecos al inicio en un activo
    response = post(df.to_csv(index_label="date").encode(), "1.0", "0.2")
    assert response.status_code == 200
    assert len(response.json()["optimal_portfolio"]) == 10
