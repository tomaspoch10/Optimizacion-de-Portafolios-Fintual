"""Errores de dominio. La API los traduce a respuestas HTTP 422 con un mensaje claro."""


class PortfolioError(Exception):
    """Error base: el request no permite construir un portafolio válido."""


class InvalidInputError(PortfolioError):
    """El CSV o los parámetros vienen mal formados o fuera de rango."""


class InfeasibleError(PortfolioError):
    """No existe ningún portafolio que cumpla todas las restricciones."""
