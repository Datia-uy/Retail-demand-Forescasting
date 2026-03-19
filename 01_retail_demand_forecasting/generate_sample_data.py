"""
Generador de datos sintéticos que replica la estructura del dataset Rossmann.
Útil para ejecutar el proyecto sin necesidad de cuenta en Kaggle.
"""
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
np.random.seed(SEED)

N_STORES = 50
START_DATE = "2013-01-01"
END_DATE = "2015-07-31"
DATA_DIR = Path("data")


def generate_store_metadata(n_stores: int) -> pd.DataFrame:
    store_types = np.random.choice(["a", "b", "c", "d"], size=n_stores, p=[0.5, 0.15, 0.25, 0.1])
    assortments = np.random.choice(["a", "b", "c"], size=n_stores, p=[0.5, 0.1, 0.4])
    competition_distance = np.random.exponential(scale=3000, size=n_stores).clip(100, 30000)

    return pd.DataFrame({
        "Store": range(1, n_stores + 1),
        "StoreType": store_types,
        "Assortment": assortments,
        "CompetitionDistance": competition_distance.astype(int),
        "Promo2": np.random.choice([0, 1], size=n_stores),
    })


def generate_sales(store_meta: pd.DataFrame) -> pd.DataFrame:
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    records = []

    store_base = {
        "a": 6000, "b": 9000, "c": 5000, "d": 4000
    }

    for _, store in store_meta.iterrows():
        store_id = store["Store"]
        base_sales = store_base[store["StoreType"]] * np.random.uniform(0.8, 1.2)

        for date in dates:
            dow = date.dayofweek  # 0=Mon, 6=Sun
            is_open = 1 if dow < 6 else int(np.random.random() < 0.3)  # ~30% open on Sunday

            if not is_open:
                sales = 0
                customers = 0
            else:
                # Seasonality: weekly + monthly
                weekly_factor = [1.1, 1.0, 0.95, 1.0, 1.2, 0.85, 0.6][dow]
                month_factor = 1 + 0.1 * np.sin(2 * np.pi * date.month / 12)

                # Promotion boost
                promo = int(np.random.random() < 0.4)
                promo_factor = 1.25 if promo else 1.0

                # State holiday
                state_holiday = "0"
                school_holiday = int(date.month in [7, 8, 12] and np.random.random() < 0.5)

                sales = int(
                    base_sales
                    * weekly_factor
                    * month_factor
                    * promo_factor
                    * np.random.uniform(0.9, 1.1)
                )
                customers = int(sales / np.random.uniform(8, 12))

                records.append({
                    "Store": store_id,
                    "DayOfWeek": dow + 1,
                    "Date": date.strftime("%Y-%m-%d"),
                    "Sales": sales,
                    "Customers": customers,
                    "Open": is_open,
                    "Promo": promo,
                    "StateHoliday": state_holiday,
                    "SchoolHoliday": school_holiday,
                })

    return pd.DataFrame(records)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    print("⚙️  Generando metadata de tiendas...")
    store_meta = generate_store_metadata(N_STORES)
    store_meta.to_csv(DATA_DIR / "store.csv", index=False)
    print(f"   ✔ store.csv: {len(store_meta)} tiendas")

    print("⚙️  Generando datos de ventas...")
    sales = generate_sales(store_meta)
    sales.to_csv(DATA_DIR / "train.csv", index=False)
    print(f"   ✔ train.csv: {len(sales):,} registros")
    print(f"\n✅ Datos sintéticos generados en '{DATA_DIR}/'")
    print("   Podés ejecutar ahora: python main.py")


if __name__ == "__main__":
    main()
