from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

DATA_PATH = Path("data/processed/master_with_garch.parquet")
TRAIN_END = "2021-12-31"
TEST_START = "2024-01-01"

# Standard HAR-RV uses daily, weekly (5d), and monthly (21d) realized vol.
# Adding rv_10d gives your requested specification.
FEATURES = ["vol_gk", "rv_5d", "rv_10d", "rv_21d"]
TARGET = "target_vol_next"


def compute_qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-8
    v_true = np.clip(y_true, eps, None) ** 2
    v_pred = np.clip(y_pred, eps, None) ** 2
    return float(np.mean(np.log(v_pred) + v_true / v_pred))


def main():
    df = pd.read_parquet(DATA_PATH)

    train = df.loc[:TRAIN_END]
    test = df.loc[TEST_START:]

    X_train, y_train = train[FEATURES].values, train[TARGET].values
    X_test, y_test = test[FEATURES].values, test[TARGET].values

    model = LinearRegression()
    model.fit(X_train, y_train)

    # Clip slightly above 0 so QLIKE log never hits negative numbers
    y_pred = np.clip(model.predict(X_test), 1e-5, None)

    rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
    mae = np.mean(np.abs(y_test - y_pred))
    qlike = compute_qlike(y_test, y_pred)

    print("=== HAR-RV BASELINE (Test Set: 2024–2026) ===")
    print(f"Features: {FEATURES}")
    print(f"HAR-RV | RMSE: {rmse:.5f} | MAE: {mae:.5f} | QLIKE: {qlike:.5f}")
    print("\nLearned Coefficients:")
    for feat, coef in zip(FEATURES, model.coef_):
        print(f"  {feat:<10}: {coef:.4f}")
    print(f"  {'intercept':<10}: {model.intercept_:.4f}")


if __name__ == "__main__":
    main()