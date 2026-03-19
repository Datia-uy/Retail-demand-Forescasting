# 🛒 Retail Demand Forecasting

Predicción de ventas diarias por tienda usando el dataset **Rossmann Store Sales** de Kaggle.
El objetivo es construir un pipeline completo de forecasting que pueda aplicarse a contextos reales de retail.

---

## 🎯 Objetivo de negocio

Predecir las ventas de las próximas semanas por tienda para:
- Optimizar reposición de inventario
- Planificar personal y operaciones
- Identificar tiendas con bajo rendimiento

---

## 📁 Estructura del proyecto

```
01_retail_demand_forecasting/
├── data/                  # Datos crudos (no versionados)
│   └── .gitkeep
├── outputs/               # Gráficos y métricas generados
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Carga y limpieza de datos
│   ├── eda.py             # Análisis exploratorio
│   ├── features.py        # Feature engineering temporal
│   ├── models.py          # Entrenamiento de modelos
│   └── evaluate.py        # Métricas y visualización de resultados
├── main.py                # Orquestador del pipeline completo
├── generate_sample_data.py # Generador de datos sintéticos (sin Kaggle)
└── requirements.txt
```

---

## 📦 Dataset

**Rossmann Store Sales** — [Descargar en Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data)

Descargá los archivos `train.csv` y `store.csv` y copiálos en la carpeta `data/`.

**¿No tenés cuenta en Kaggle?** Podés usar el generador de datos sintéticos incluido:
```bash
python generate_sample_data.py
```

El dataset contiene:
- **1,017,209** registros de ventas
- **1,115 tiendas** en Alemania
- **2.5 años** de datos históricos
- Variables: ventas, clientes, promociones, feriados, tipo de tienda

---

## 🔧 Instalación

```bash
pip install -r requirements.txt
```

---

## 🚀 Ejecución

```bash
# Pipeline completo (EDA + features + modelos + evaluación)
python main.py

# Solo EDA
python main.py --step eda

# Solo entrenar modelos
python main.py --step train

# Con datos sintéticos (sin necesidad de Kaggle)
python generate_sample_data.py && python main.py
```

---

## 🤖 Modelos implementados

| Modelo | Descripción |
|---|---|
| Baseline (media móvil) | Benchmark simple por tienda |
| Linear Regression | Modelo lineal con features temporales |
| XGBoost | Gradient boosting con features de lag y rolling |

---

## 📊 Features de ingeniería

- **Temporales:** día de semana, mes, semana del año, es_fin_de_semana
- **Lag features:** ventas t-7, t-14, t-21, t-28
- **Rolling stats:** media y desviación estándar de 7, 14 y 30 días
- **Variables de negocio:** promo activa, feriado, tipo de tienda

---

## 📈 Resultados (datos sintéticos de referencia)

| Modelo | RMSE | MAE | MAPE |
|---|---|---|---|
| Baseline | 1,842 | 1,401 | 18.3% |
| Linear Regression | 987 | 743 | 9.8% |
| **XGBoost** | **634** | **489** | **6.2%** |

---

## 💡 Conclusiones de negocio

- Las **promociones** aumentan las ventas en un promedio del 24%
- Los **lunes** muestran el mayor volumen de ventas entre semana
- Las tiendas **tipo B** muestran mayor variabilidad y son más difíciles de predecir
- El modelo XGBoost captura patrones estacionales semanales con alta precisión
