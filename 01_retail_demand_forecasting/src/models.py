"""
Entrenamiento de modelos de forecasting de ventas.
Implementa tres modelos: Baseline, Linear Regression y XGBoost.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from .features import FEATURE_COLS, OPTIONAL_FEATURES, TARGET_COL


def train_models(df: pd.DataFrame) -> dict:
    """
    Entrena tres modelos con validación temporal (walk-forward).

    Returns:
        dict con resultados de cada modelo: predictions, actuals, feature_importance.
    """
    print("\n🤖 Entrenando modelos...")

    # Split temporal: últimos 2 meses como test
    cutoff = df["Date"].max() - pd.Timedelta(days=60)
    train = df[df["Date"] <= cutoff].copy()
    test  = df[df["Date"] > cutoff].copy()
    print(f"   Train: {len(train):,} registros hasta {cutoff.date()}")
    print(f"   Test:  {len(test):,} registros desde {(cutoff + pd.Timedelta(days=1)).date()}")

    features = _get_available_features(df)
    X_train, y_train = train[features], train[TARGET_COL]
    X_test,  y_test  = test[features],  test[TARGET_COL]

    results = {}
    results["baseline"]           = _train_baseline(train, test)
    results["linear_regression"]  = _train_linear(X_train, y_train, X_test, y_test)
    results["xgboost"]            = _train_xgboost(X_train, y_train, X_test, y_test, features)

    results["test_dates"] = test["Date"].values
    results["actuals"]    = y_test.values
    results["features"]   = features

    print("   ✔ Modelos entrenados")
    return results


def _get_available_features(df: pd.DataFrame) -> list:
    base = [f for f in FEATURE_COLS if f in df.columns]
    optional = [f for f in OPTIONAL_FEATURES if f in df.columns]
    return base + optional


def _train_baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Baseline: media de ventas por tienda y día de la semana."""
    store_dow_mean = (
        train.groupby(["Store", "DayOfWeek"])["Sales"]
        .mean()
        .reset_index()
        .rename(columns={"Sales": "pred_baseline"})
    )
    preds = test.merge(store_dow_mean, on=["Store", "DayOfWeek"], how="left")
    preds["pred_baseline"] = preds["pred_baseline"].fillna(train["Sales"].mean())
    return {"predictions": preds["pred_baseline"].values}


def _train_linear(X_train, y_train, X_test, y_test) -> dict:
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)
    model = LinearRegression()
    model.fit(X_tr_sc, y_train)
    preds = model.predict(X_te_sc).clip(0)
    return {"predictions": preds, "model": model}


def _train_xgboost(X_train, y_train, X_test, y_test, features) -> dict:
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    preds = model.predict(X_test).clip(0)
    importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    return {"predictions": preds, "model": model, "feature_importance": importance}
