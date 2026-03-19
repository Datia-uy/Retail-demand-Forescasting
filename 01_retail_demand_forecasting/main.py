"""
Pipeline principal de Retail Demand Forecasting.
Orquesta carga de datos, EDA, feature engineering, entrenamiento y evaluación.

Uso:
    python main.py                  # Pipeline completo
    python main.py --step eda       # Solo EDA
    python main.py --step train     # Solo entrenamiento
    python main.py --data data/     # Especificar carpeta de datos
"""
import argparse
from pathlib import Path
from src.data_loader import load_data, print_summary
from src.eda import run_eda
from src.features import engineer_features
from src.models import train_models
from src.evaluate import evaluate_models


def parse_args():
    parser = argparse.ArgumentParser(description="Retail Demand Forecasting Pipeline")
    parser.add_argument("--data",  default="data",   help="Carpeta con train.csv y store.csv")
    parser.add_argument("--step",  default="all",    choices=["all", "eda", "train"],
                        help="Paso a ejecutar: all | eda | train")
    parser.add_argument("--output", default="outputs", help="Carpeta de outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 55)
    print("  🛒 Retail Demand Forecasting — Pipeline")
    print("=" * 55)

    # 1. Carga de datos
    df = load_data(data_dir=args.data)
    print_summary(df)

    if args.step in ("all", "eda"):
        # 2. Análisis exploratorio
        run_eda(df, output_dir=f"{args.output}/eda")

    if args.step in ("all", "train"):
        # 3. Feature engineering
        df_feat = engineer_features(df)

        # 4. Entrenamiento
        results = train_models(df_feat)

        # 5. Evaluación
        metrics = evaluate_models(results, output_dir=f"{args.output}/evaluation")

        print("\n" + "=" * 55)
        print("  ✅ Pipeline completado")
        print(f"  Mejor modelo: XGBoost (MAPE: {metrics.loc['xgboost', 'mape']:.1f}%)")
        print(f"  Outputs en: {args.output}/")
        print("=" * 55)


if __name__ == "__main__":
    main()
