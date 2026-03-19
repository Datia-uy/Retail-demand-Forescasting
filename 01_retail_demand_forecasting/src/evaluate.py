"""
Evaluación de modelos y visualización de resultados.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.rcParams.update({"figure.dpi": 120, "font.size": 11})


def evaluate_models(results: dict, output_dir: str = "outputs/evaluation") -> pd.DataFrame:
    """
    Calcula métricas y genera visualizaciones para todos los modelos.

    Returns:
        DataFrame con métricas comparativas.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    actuals = results["actuals"]
    model_names = ["baseline", "linear_regression", "xgboost"]

    print("\n📈 Evaluando modelos...")
    metrics_list = []
    for name in model_names:
        preds = results[name]["predictions"]
        m = _compute_metrics(actuals, preds)
        m["model"] = name
        metrics_list.append(m)
        print(f"   {name:20s} | RMSE: {m['rmse']:,.0f} | MAE: {m['mae']:,.0f} | MAPE: {m['mape']:.1f}%")

    metrics_df = pd.DataFrame(metrics_list).set_index("model")

    _plot_metrics_comparison(metrics_df, out)
    _plot_predictions_vs_actual(results, out)
    if "feature_importance" in results.get("xgboost", {}):
        _plot_feature_importance(results["xgboost"]["feature_importance"], out)

    metrics_df.to_csv(out / "metrics.csv")
    print(f"   ✔ Resultados guardados en {out}/")
    return metrics_df


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae  = np.mean(np.abs(y_true - y_pred))
    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {"rmse": rmse, "mae": mae, "mape": mape}


def _plot_metrics_comparison(metrics_df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ["#90CAF9", "#42A5F5", "#1565C0"]
    for i, col in enumerate(["rmse", "mae", "mape"]):
        axes[i].bar(metrics_df.index, metrics_df[col], color=colors)
        axes[i].set_title(col.upper())
        axes[i].set_xticklabels(metrics_df.index, rotation=20, ha="right")
        axes[i].grid(axis="y", alpha=0.3)
    fig.suptitle("Comparación de métricas por modelo", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out / "01_comparacion_modelos.png")
    plt.close()


def _plot_predictions_vs_actual(results: dict, out: Path) -> None:
    actuals = results["actuals"]
    dates   = pd.to_datetime(results["test_dates"])

    # Agregamos por fecha para graficar serie temporal
    df_plot = pd.DataFrame({"Date": dates, "Actual": actuals})
    df_plot["XGBoost"] = results["xgboost"]["predictions"]
    df_plot["Baseline"] = results["baseline"]["predictions"]
    df_plot = df_plot.groupby("Date")[["Actual", "XGBoost", "Baseline"]].mean().reset_index()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df_plot["Date"], df_plot["Actual"],  label="Real",     color="black",   linewidth=1.5)
    ax.plot(df_plot["Date"], df_plot["XGBoost"], label="XGBoost",  color="#1565C0", linewidth=1.2, linestyle="--")
    ax.plot(df_plot["Date"], df_plot["Baseline"],label="Baseline", color="#EF9A9A", linewidth=1, linestyle=":")
    ax.set(title="Predicciones vs ventas reales (período de test)",
           xlabel="Fecha", ylabel="Ventas promedio ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "02_predicciones_vs_real.png")
    plt.close()


def _plot_feature_importance(importance: pd.Series, out: Path) -> None:
    top15 = importance.head(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    top15[::-1].plot(kind="barh", ax=ax, color="#1565C0")
    ax.set(title="Feature Importance — XGBoost (Top 15)",
           xlabel="Importancia", ylabel="Feature")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "03_feature_importance.png")
    plt.close()
