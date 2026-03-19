"""
Feature engineering para forecasting de ventas.
Genera features temporales, lag features y rolling statistics.
"""
import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera el conjunto completo de features para los modelos de ML.

    Args:
        df: DataFrame limpio con columna Date y Sales.

    Returns:
        DataFrame enriquecido con features de ingeniería.
    """
    print("\n⚙️  Generando features...")
    df = df.copy().sort_values(["Store", "Date"])

    df = _add_date_features(df)
    df = _add_lag_features(df)
    df = _add_rolling_features(df)
    df = _add_store_features(df)

    before = len(df)
    df = df.dropna()
    print(f"   ✔ Features generadas. Registros: {before:,} → {len(df):,} (drop NaN de lags)")
    return df


def _add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df["year"]         = df["Date"].dt.year
    df["month"]        = df["Date"].dt.month
    df["week"]         = df["Date"].dt.isocalendar().week.astype(int)
    df["day_of_month"] = df["Date"].dt.day
    df["quarter"]      = df["Date"].dt.quarter
    df["is_weekend"]   = (df["DayOfWeek"] >= 6).astype(int)
    df["is_month_end"] = df["Date"].dt.is_month_end.astype(int)
    df["is_month_start"] = df["Date"].dt.is_month_start.astype(int)
    return df


def _add_lag_features(df: pd.DataFrame, lags: list = [7, 14, 21, 28]) -> pd.DataFrame:
    for lag in lags:
        df[f"sales_lag_{lag}"] = df.groupby("Store")["Sales"].shift(lag)
    return df


def _add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    for window in [7, 14, 30]:
        rolled = df.groupby("Store")["Sales"].shift(1).rolling(window)
        df[f"sales_rolling_mean_{window}"] = rolled.mean().values
        df[f"sales_rolling_std_{window}"]  = rolled.std().values
    return df


def _add_store_features(df: pd.DataFrame) -> pd.DataFrame:
    # Encode StoreType si existe
    if "StoreType" in df.columns:
        df["StoreType"] = df["StoreType"].astype("category").cat.codes
    if "Assortment" in df.columns:
        df["Assortment"] = df["Assortment"].astype("category").cat.codes
    return df


FEATURE_COLS = [
    "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday",
    "year", "month", "week", "day_of_month", "quarter",
    "is_weekend", "is_month_end", "is_month_start",
    "sales_lag_7", "sales_lag_14", "sales_lag_21", "sales_lag_28",
    "sales_rolling_mean_7", "sales_rolling_mean_14", "sales_rolling_mean_30",
    "sales_rolling_std_7", "sales_rolling_std_14", "sales_rolling_std_30",
]

OPTIONAL_FEATURES = ["StoreType", "Assortment", "CompetitionDistance"]

TARGET_COL = "Sales"
