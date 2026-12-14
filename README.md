# Portfolio Optimizer

Servicio REST en Python que, a partir de los retornos diarios de un universo de activos, entrega el portafolio de **máximo retorno esperado** con una **volatilidad anual menor o igual a `risk_level`** y un **peso por activo menor o igual a `max_weight`**.

- **URL pública:** https://portfolio-optimizer-hs9c.onrender.com
- **Documentación interactiva:** https://portfolio-optimizer-hs9c.onrender.com/docs

> El servicio está en el plan gratis de Render, que se suspende tras 15 minutos sin tráfico. Si no ha recibido llamadas recientes, la primera puede tardar alrededor de un minuto mientras se levanta; las siguientes responden de inmediato.

```bash
curl -X POST https://portfolio-optimizer-hs9c.onrender.com/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@data/sample_returns.csv" \
  -F "risk_level=0.10" \
  -F "max_weight=0.15"
```

```json
{
  "optimal_portfolio": {
    "ASSET_01": 0.15, "ASSET_02": 0.15, "ASSET_03": 0.15, "ASSET_04": 0.15,
    "ASSET_05": 0.15, "ASSET_06": 0.085268, "ASSET_07": 0.0, "ASSET_08": 0.0,
    "ASSET_09": 0.0, "ASSET_10": 0.028859, "ASSET_11": 0.088676, "ASSET_12": 0.047198
  }
}
```

---

## Método de optimización: Markowitz (media-varianza) con tope de volatilidad

### El problema

```
maximizar    μᵀw                          retorno esperado anual del portafolio
sujeto a     √(wᵀΣw) ≤ risk_level         volatilidad anual
             Σ wᵢ = 1                     todo el capital invertido
             0 ≤ wᵢ ≤ max_weight          sin ventas cortas, tope por activo
```

- **μ (retornos esperados):** promedio de los retornos diarios × 252.
- **Σ (matriz de covarianza):** estimada con **Ledoit-Wolf** y anualizada (× 252).
- **Solver:** [cvxpy](https://www.cvxpy.org/) con Clarabel. La restricción de riesgo se escribe como una norma, `‖Lᵀw‖₂ ≤ risk_level` con `Σ = LLᵀ` (Cholesky). Eso la convierte en un cono de segundo orden, que se resuelve de forma estable y permite comparar directo contra `risk_level`.

### Por qué este método

1. **Usa los parámetros de la API tal como vienen.** `risk_level` es el tope de la medida de riesgo y `max_weight` el tope por activo. Otros criterios, como mínima varianza, máximo Sharpe o risk parity, eligen su propio nivel de riesgo y dejarían `risk_level` sin uso.
2. **Es convexo.** El solver garantiza el óptimo global y resuelve en milisegundos, incluso con cientos de activos.
3. **Necesita solo lo que viene en el input.** Black-Litterman requiere capitalizaciones de mercado y views, y beta requiere un benchmark. Nada de eso se entrega.
4. **Es el estándar de la industria**, fácil de auditar y de explicar.

### Por qué la volatilidad como métrica de riesgo

Es la medida estándar y la interpretación natural de `risk_level` (por ejemplo, `0.15` = 15% de volatilidad anual). Se consideraron otras:

| Métrica | Decisión |
|---|---|
| **VaR** | Descartada: no es convexa (el optimizador puede quedar en óptimos locales) y no es subaditiva (puede castigar la diversificación). |
| **CVaR** | Buena alternativa: mira las pérdidas extremas y con la formulación de Rockafellar–Uryasev es un problema lineal. Necesita más datos para ser confiable con niveles altos. Queda como mejora (ver abajo). |
| **Beta** | Descartada: requiere un benchmark de mercado que no viene en el input. |

### Decisiones para hacerlo robusto

- **Ledoit-Wolf** en vez de la covarianza muestral. Con muchos activos y pocos días, la covarianza muestral tiene correlaciones espurias y está mal condicionada. Ledoit-Wolf la "encoge" hacia una estructura más simple.
- **`max_weight` como regularización.** Markowitz es un "maximizador de errores": se concentra en los activos cuyo retorno histórico fue alto, aunque haya sido suerte. El tope por activo obliga a diversificar.
- **Si `risk_level` es imposible, se avisa.** Primero se calcula la volatilidad mínima alcanzable (portafolio de mínima varianza con los mismos límites). Si `risk_level` es menor, se responde `422` con ese mínimo. No se devuelve un portafolio distinto al pedido sin avisar.

---

## Supuestos

| Supuesto | Detalle |
|---|---|
| Formato del CSV | Primera columna = fecha; una columna por ticker (el header es el ticker); una fila por día. |
| Unidades de los retornos | Decimales: `0.01` = 1%. Si parecen venir en porcentaje, se rechaza el archivo. |
| `risk_level` | Volatilidad **anual** en decimales: `0.15` = 15%, `1.0` = 100%. |
| `max_weight` | Peso máximo por activo en decimales, en `(0, 1]`. |
| Anualización | 252 días hábiles. |
| Long-only | No se permiten pesos negativos (ventas cortas). |
| Datos faltantes | Se descartan columnas sin datos y luego las fechas con algún valor vacío. Se exigen al menos 20 días completos. |

## Errores

Todos responden `{"detail": "<mensaje>"}`.

| Código | Caso |
|---|---|
| `422` | CSV vacío, mal formado, sin columnas numéricas, con menos de 20 días o en porcentaje. |
| `422` | `risk_level ≤ 0`, `max_weight` fuera de `(0, 1]` o parámetros no numéricos. |
| `422` | `N × max_weight < 1`: con N activos no se alcanza a invertir el 100%. El mensaje indica el mínimo necesario. |
| `422` | `risk_level` menor que la volatilidad mínima alcanzable. El mensaje indica el valor mínimo que sí funciona. |
| `413` | Archivo de más de 10 MB. |

---

## Correr localmente

Requiere Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

uvicorn app.main:app --reload --port 8080
# http://localhost:8080/docs

pytest -q
```

Con Docker:

```bash
docker build -t portfolio-optimizer .
docker run -p 8080:8080 portfolio-optimizer
```

### Datos de ejemplo

`data/sample_returns.csv` tiene **retornos sintéticos** (no reales) de 12 activos durante 504 días hábiles, generados con un modelo de un factor (`scripts/generate_sample_data.py`, semilla fija). Sirven para probar el servicio sin depender de datos externos.

---

## Deploy

El servicio es un contenedor sin estado que escucha en la variable `PORT`, así que corre en cualquier plataforma de contenedores.

**Google Cloud Run (recomendado):**

```bash
gcloud run deploy portfolio-optimizer \
  --source . \
  --region southamerica-west1 \
  --allow-unauthenticated \
  --memory 1Gi
```

**Render:** New → Web Service → conectar el repo → Runtime "Docker". En el plan gratis el servicio se suspende tras 15 minutos sin tráfico, y la primera llamada después de eso tarda alrededor de un minuto.

---

## Estructura

```
app/
  main.py        API (FastAPI): endpoint, validación HTTP, límite de tamaño, logs
  data.py        Lectura y limpieza del CSV
  optimizer.py   Modelo: estimación de μ y Σ, factibilidad, optimización
  errors.py      Errores de dominio → HTTP 422
tests/           Tests del modelo (restricciones, casos límite) y de la API
scripts/         Generador de datos de ejemplo
data/            CSV de ejemplo (sintético)
.github/         CI: corre los tests en cada push
```

La lógica del modelo no depende de FastAPI: `optimize_portfolio(returns, risk_level, max_weight)` se puede usar y testear por separado.

---

## Limitaciones y mejoras posibles

- **Los retornos esperados son ruidosos.** El promedio histórico es un mal estimador del retorno futuro. En los datos de ejemplo, `ASSET_09` se simuló con un retorno esperado de +11% anual, pero en esos 2 años su promedio salió −18,7%, así que el modelo no le asigna peso. Mejoras posibles:
  - aplicar shrinkage a μ (por ejemplo, James-Stein, o encogerlo hacia el promedio del universo);
  - usar **Black-Litterman** si se dispone de capitalizaciones de mercado y views.
- **CVaR como métrica alternativa** (Rockafellar–Uryasev) para capturar mejor las pérdidas extremas sin asumir retornos simétricos. Podría exponerse con un parámetro opcional `risk_measure=vol|cvar`.
- **La restricción de riesgo no siempre se ocupa completa.** Si `risk_level` es alto, el límite que manda es `max_weight` y la volatilidad final queda por debajo del tope. Por ejemplo, con los datos de ejemplo, `risk_level=1.0` da una volatilidad de ~19%.
- **Historias de distinto largo:** hoy se usan solo las fechas en que todos los activos tienen dato. Con universos heterogéneos convendría estimar la covarianza por pares o con modelos de factores.
- **Costos de transacción y rebalanceo:** el modelo no considera un portafolio inicial ni los costos de moverse desde él.
