"""API REST del servicio de optimización de portafolios."""

import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.data import parse_returns_csv
from app.errors import PortfolioError
from app.optimizer import optimize_portfolio

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_returns.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("portfolio-optimizer")

app = FastAPI(
    title="Portfolio Optimizer",
    description=(
        "Portafolio de máximo retorno esperado con volatilidad anual <= risk_level "
        "y peso por activo <= max_weight (Markowitz, long-only)."
    ),
    version="1.0.0",
)


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Interfaz web para probar el servicio desde el navegador."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/sample-returns.csv", include_in_schema=False)
def sample_returns() -> FileResponse:
    """CSV de ejemplo (retornos sintéticos) para probar sin datos propios."""
    return FileResponse(SAMPLE_CSV, media_type="text/csv", filename="sample_returns.csv")


@app.get("/health")
def health() -> dict:
    """Chequeo de vida para el proveedor de hosting."""
    return {"status": "ok"}


@app.post("/optimize-portfolio")
async def optimize(
    file: UploadFile = File(..., description="CSV de retornos diarios: fecha + una columna por ticker"),
    risk_level: float = Form(..., description="Volatilidad anual máxima (0.15 = 15%)"),
    max_weight: float = Form(..., description="Peso máximo por activo (0.15 = 15%)"),
) -> dict:
    content = await file.read(MAX_FILE_BYTES + 1)
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(413, f"El archivo supera el máximo de {MAX_FILE_BYTES // 2**20} MB.")

    try:
        returns = parse_returns_csv(content)
        # El solver es CPU-intensivo: se corre fuera del event loop para no bloquearlo.
        result = await run_in_threadpool(optimize_portfolio, returns, risk_level, max_weight)
    except PortfolioError as exc:
        logger.info("Request rechazado: %s", exc)
        raise HTTPException(422, str(exc)) from exc

    logger.info(
        "Optimizado: %d activos, %d días, risk_level=%s, max_weight=%s -> "
        "retorno esperado=%.4f, volatilidad=%.4f",
        returns.shape[1], returns.shape[0], risk_level, max_weight,
        result.expected_return, result.volatility,
    )
    return {"optimal_portfolio": {t: round(w, 6) for t, w in result.weights.items()}}
