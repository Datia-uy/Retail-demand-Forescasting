"""
Carga y limpieza de datos del dataset Rossmann Store Sales.
"""
import pandas as pd
import numpy as np
from pathlib import Path


def load_data(data_dir: str = "data") -> pd.DataFrame:
    """
    Carga train.csv y store.csv, los une y aplica limpieza básica.
    """
    data_path = Path(data_dir)
    train_path = data_path / "train.csv"
    store_path = data_path / "store.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            f"No se encontró {train_path}.\n"
            "Opciones:\n"
            "  1. Descargá train.csv y store.csv desde Kaggle → data/\n"
            "  2. Ejecutá: python generate_sample_data.py"
        )

    print("📂 Cargando datos...")
    train = pd.read_csv(train_path, parse_dates=["Date"])
    store = pd.read_csv(store_path)
    df = train.merge(store, on="Store", how="left")
    print(f"   ✔ Registros cargados: {len(df):,}")

    df = _clean_data(df)
    print(f"   ✔ Registros tras limpieza: {len(df):,}")
    return df


def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza y validación del dataset."""
    df = df[(df["Open"] == 1) & (df["Sales"] > 0)].copy()
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(
        df["CompetitionDistance"].median()
    )
    df["StateHoliday"] = (df["StateHoliday"].replace("0", 0).fillna(0) != 0).astype(int)
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Imprime un resumen del dataset."""
    print("\n📊 Resumen del dataset:")
    print(f"   Período:         {df['Date'].min().date()} → {df['Date'].max().date()}")
    print(f"   Tiendas:         {df['Store'].nunique()}")
    print(f"   Registros:       {len(df):,}")
    print(f"   Venta promedio:  ${df['Sales'].mean():,.0f}")
    print(f"   Venta mediana:   ${df['Sales'].median():,.0f}")
    print(f"   Venta máxima:    ${df['Sales'].max():,.0f}")
