import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
import xgboost as xgb

DATA_DIR = os.path.join("data", "processed")
SEED = 42
tf.keras.utils.set_random_seed(SEED)


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    spearman = float(spearmanr(y_true, y_pred).statistic)
    print(f"{name:<22} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | Spearman: {spearman:.3f}")
    return {"model": name, "mae": round(mae, 4), "rmse": round(rmse, 4), "spearman": round(spearman, 4)}


def main() -> None:
    X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).values.ravel()
    X_val = pd.read_csv(os.path.join(DATA_DIR, "X_val.csv"))
    y_val = pd.read_csv(os.path.join(DATA_DIR, "y_val.csv")).values.ravel()
    X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).values.ravel()
    raw_test = pd.read_csv(os.path.join(DATA_DIR, "test_raw_readable.csv"))

    print("\n" + "=" * 64)
    print(" MODEL COMPARISON ON CHRONOLOGICAL TEST SET (2025-2026)")
    print("=" * 64)

    metrics = []

    # 1. Baseline: Linear Regression
    lr_model = LinearRegression().fit(X_train, y_train)
    metrics.append(evaluate("Linear Regression", y_test, lr_model.predict(X_test)))

    # 2. Level-0: Tuned XGBoost
    xgb_grid = GridSearchCV(
        estimator=xgb.XGBRegressor(random_state=SEED),
        param_grid={"max_depth": [3, 5], "learning_rate": [0.05, 0.1], "n_estimators": [50, 100]},
        scoring="neg_mean_absolute_error",
        cv=2,
    )
    xgb_grid.fit(X_train, y_train)
    xgb_model = xgb_grid.best_estimator_
    y_pred_xgb_test = xgb_model.predict(X_test)
    metrics.append(evaluate("XGBoost (Tuned)", y_test, y_pred_xgb_test))

    # 3. Level-0: Keras DNN
    dnn_model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1, activation="linear"),
    ])
    dnn_model.compile(optimizer=Adam(learning_rate=0.01), loss="mse")
    dnn_model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)
    y_pred_dnn_test = dnn_model.predict(X_test, verbose=0).ravel()
    metrics.append(evaluate("Keras DNN", y_test, y_pred_dnn_test))

    # 4. Level-1 Meta-Model: Ridge Stacking Ensemble
    X_meta_val = pd.DataFrame({
        "xgb": xgb_model.predict(X_val),
        "dnn": dnn_model.predict(X_val, verbose=0).ravel(),
    })
    meta_model = Ridge().fit(X_meta_val, y_val)

    X_meta_test = pd.DataFrame({"xgb": y_pred_xgb_test, "dnn": y_pred_dnn_test})
    y_pred_stack = meta_model.predict(X_meta_test)
    metrics.append(evaluate("Stacking Ensemble", y_test, y_pred_stack))

    print(f"\nBest XGBoost params: {xgb_grid.best_params_}")

    # Feature importance
    fi_df = (
        pd.DataFrame({"Feature": X_train.columns, "Importance_Pct": xgb_model.feature_importances_ * 100})
        .sort_values(by="Importance_Pct", ascending=False)
        .reset_index(drop=True)
    )
    print("\nTop-5 Feature Importances (XGBoost):")
    print(fi_df.head(5).to_string(index=False, float_format="%.1f%%"))

    # Per-race ranking and podium accuracy
    raw_test["Predicted_Pos"] = np.round(y_pred_stack, 2)
    raw_test["Predicted_Rank"] = (
        raw_test.groupby(["Season", "Round"])["Predicted_Pos"]
        .rank(method="first")
        .astype(int)
    )

    podium_hits = 0
    race_groups = raw_test.groupby(["Season", "Round"])
    total_races = len(race_groups)

    for _, race in race_groups:
        actual_top3 = set(race[race["Position"] <= 3]["Abbreviation"])
        pred_top3 = set(race[race["Predicted_Rank"] <= 3]["Abbreviation"])
        podium_hits += len(actual_top3.intersection(pred_top3))

    podium_acc = (podium_hits / (total_races * 3)) * 100
    print(
        f"\nPodium (Top-3) Accuracy: {podium_acc:.1f}% "
        f"({podium_hits}/{total_races * 3} positions across {total_races} test races)"
    )

    # Save artifacts for visualization script
    fi_df.to_csv(os.path.join(DATA_DIR, "feature_importance.csv"), index=False)
    raw_test.to_csv(os.path.join(DATA_DIR, "test_predictions.csv"), index=False)
    with open(os.path.join(DATA_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "models": metrics,
                "best_xgb_params": xgb_grid.best_params_,
                "podium_hits": podium_hits,
                "podium_total": total_races * 3,
                "podium_accuracy_pct": round(podium_acc, 1),
                "test_races": total_races,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()