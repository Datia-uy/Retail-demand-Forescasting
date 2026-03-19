"""
Análisis exploratorio de datos (EDA) para el dataset de ventas Rossmann.
Genera visualizaciones guardadas en el directorio de outputs.
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path

PALETTE = "viridis"
plt.rcParams.update({"figure.dpi": 120, "font.size": 11})


def run_eda(df: pd.DataFrame, output_dir: str = "outputs/eda") -> None:
    """Ejecuta el EDA completo y guarda los gráficos."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\n🔍 Ejecutando análisis exploratorio...")
    _plot_sales_over_time(df, out)
    _plot_sales_by_dow(df, out)
    _plot_promo_effect(df, out)
    _plot_sales_distribution(df, out)
    _plot_store_type_comparison(df, out)
    print(f"   ✔ Gráficos guardados en {out}/")


def _plot_sales_over_time(df: pd.DataFrame, out: Path) -> None:
    daily = df.groupby("Date")["Sales"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(daily["Date"], daily["Sales"], linewidth=0.8, color="#2196F3")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=30)
    ax.set(title="Ventas diarias promedio (todas las tiendas)",
           xlabel="Fecha", ylabel="Ventas promedio ($)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "01_ventas_en_el_tiempo.png")
    plt.close()


def _plot_sales_by_dow(df: pd.DataFrame, out: Path) -> None:
    dow_map = {1: "Lun", 2: "Mar", 3: "Mié", 4: "Jue", 5: "Vie", 6: "Sáb", 7: "Dom"}
    df = df.copy()
    df["DayName"] = df["DayOfWeek"].map(dow_map)
    order = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=df, x="DayName", y="Sales", order=order,
                palette=PALETTE, ax=ax, estimator="mean", errorbar=None)
    ax.set(title="Ventas promedio por día de la semana",
           xlabel="Día", ylabel="Ventas promedio ($)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "02_ventas_por_dia.png")
    plt.close()


def _plot_promo_effect(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x="Promo", y="Sales", palette=["#90CAF9", "#1565C0"], ax=ax)
    ax.set(title="Efecto de las promociones sobre las ventas",
           xlabel="Promoción activa", ylabel="Ventas ($)")
    ax.set_xticklabels(["Sin promo", "Con promo"])
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "03_efecto_promocion.png")
    plt.close()


def _plot_sales_distribution(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["Sales"], bins=60, color="#1976D2", edgecolor="white", linewidth=0.3)
    ax.axvline(df["Sales"].mean(), color="red", linestyle="--", label=f"Media: ${df['Sales'].mean():,.0f}")
    ax.axvline(df["Sales"].median(), color="orange", linestyle="--", label=f"Mediana: ${df['Sales'].median():,.0f}")
    ax.set(title="Distribución de ventas", xlabel="Ventas ($)", ylabel="Frecuencia")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "04_distribucion_ventas.png")
    plt.close()


def _plot_store_type_comparison(df: pd.DataFrame, out: Path) -> None:
    if "StoreType" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x="StoreType", y="Sales", palette=PALETTE, ax=ax)
    ax.set(title="Ventas por tipo de tienda", xlabel="Tipo de tienda", ylabel="Ventas ($)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "05_ventas_por_tipo_tienda.png")
    plt.close()
