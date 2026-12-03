import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
import xgboost as xgb

DATA_DIR = os.path.join("data", "processed")
SEED = 42
N_CV_SPLITS = 4
tf.keras.utils.set_random_seed(SEED)


def build_race_time_series_splits(
    train_meta: pd.DataFrame, n_splits: int = N_CV_SPLITS
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build expanding-window CV splits strictly grouped by complete race weekends."""
    unique_races = (
        train_meta[["Season", "Round"]]
        .drop_duplicates()
        .sort_values(["Season", "Round"])
        .reset_index(drop=True)
    )
    race_keys = list(zip(train_meta["Season"], train_meta["Round"]))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    splits = []
    print(f"Building {n_splits}-fold expanding-window CV by complete race weekends:")
    for fold_idx, (tr_race_idx, va_race_idx) in enumerate(tscv.split(unique_races), start=1):
        tr_races = unique_races.iloc[tr_race_idx]
        va_races = unique_races.iloc[va_race_idx]

        tr_set = set(map(tuple, tr_races.values))
        va_set = set(map(tuple, va_races.values))

        tr_rows = np.array([i for i, k in enumerate(race_keys) if k in tr_set])
        va_rows = np.array([i for i, k in enumerate(race_keys) if k in va_set])
        splits.append((tr_rows, va_rows))

        tr_start = f"{int(tr_races.iloc[0]['Season'])}-R{int(tr_races.iloc[0]['Round'])}"
        tr_end = f"{int(tr_races.iloc[-1]['Season'])}-R{int(tr_races.iloc[-1]['Round'])}"
        va_start = f"{int(va_races.iloc[0]['Season'])}-R{int(va_races.iloc[0]['Round'])}"
        va_end = f"{int(va_races.iloc[-1]['Season'])}-R{int(va_races.iloc[-1]['Round'])}"
        print(
            f"  Fold {fold_idx}: Train {tr_start}..{tr_end} ({len(tr_races)} races) "
            f"-> Val {va_start}..{va_end} ({len(va_races)} races)"
        )

    return splits


def compute_podium_metrics(raw_test: pd.DataFrame, y_pred: np.ndarray) -> tuple[int, int, float]:
    """Evaluate Top-3 podium identification accuracy per race weekend."""
    df_eval = raw_test[["Season", "Round", "Abbreviation", "Position"]].copy()
    df_eval["Predicted_Pos"] = y_pred
    df_eval["Predicted_Rank"] = (
        df_eval.groupby(["Season", "Round"])["Predicted_Pos"]
        .rank(method="first")
        .astype(int)
    )

    hits = 0
    groups = df_eval.groupby(["Season", "Round"])
    total_slots = len(groups) * 3

    for _, race in groups:
        actual_top3 = set(race[race["Position"] <= 3]["Abbreviation"])
        pred_top3 = set(race[race["Predicted_Rank"] <= 3]["Abbreviation"])
        hits += len(actual_top3.intersection(pred_top3))

    return hits, total_slots, (hits / total_slots) * 100.0


def evaluate_model(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    raw_test: pd.DataFrame,
    val_mae: float | None = None,
) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    spearman = float(spearmanr(y_true, y_pred).statistic)
    hits, total_slots, podium_acc = compute_podium_metrics(raw_test, y_pred)

    val_str = f"{val_mae:.2f}" if val_mae is not None else "fit*"
    print(
        f"{name:<20} | Val MAE: {val_str:<4} | "
        f"Test MAE: {mae:.2f} | RMSE: {rmse:.2f} | Spearman: {spearman:.3f} | "
        f"Top-3: {podium_acc:5.1f}% ({hits}/{total_slots})"
    )
    return {
        "model": name,
        "val_mae": round(val_mae, 4) if val_mae is not None else None,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "spearman": round(spearman, 4),
        "podium_hits": hits,
        "podium_total": total_slots,
        "podium_accuracy_pct": round(podium_acc, 1),
    }


def main() -> None:
    X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).values.ravel()
    train_meta = pd.read_csv(os.path.join(DATA_DIR, "train_meta.csv"))
    X_val = pd.read_csv(os.path.join(DATA_DIR, "X_val.csv"))
    y_val = pd.read_csv(os.path.join(DATA_DIR, "y_val.csv")).values.ravel()
    X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).values.ravel()
    raw_test = pd.read_csv(os.path.join(DATA_DIR, "test_raw_readable.csv"))

    cv_splits = build_race_time_series_splits(train_meta, n_splits=N_CV_SPLITS)

    print("\n" + "=" * 96)
    print(" MODEL COMPARISON ON CHRONOLOGICAL HOLDOUT TEST SET (11 RACES: 2025 R18-R24 & 2026 R1-R4)")
    print("=" * 96)

    metrics = []
    test_preds = {}

    # 1. Baseline: Linear Regression
    lr_model = LinearRegression().fit(X_train, y_train)
    lr_val_mae = float(mean_absolute_error(y_val, lr_model.predict(X_val)))
    test_preds["Linear Regression"] = lr_model.predict(X_test)
    metrics.append(
        evaluate_model("Linear Regression", y_test, test_preds["Linear Regression"], raw_test, lr_val_mae)
    )

    # 2. Level-0: Tuned XGBoost with race-level expanding-window CV
    xgb_grid = GridSearchCV(
        estimator=xgb.XGBRegressor(random_state=SEED),
        param_grid={"max_depth": [3, 5], "learning_rate": [0.05, 0.1], "n_estimators": [50, 100]},
        scoring="neg_mean_absolute_error",
        cv=cv_splits,
    )
    xgb_grid.fit(X_train, y_train)
    xgb_model = xgb_grid.best_estimator_
    xgb_val_pred = xgb_model.predict(X_val)
    xgb_val_mae = float(mean_absolute_error(y_val, xgb_val_pred))
    test_preds["XGBoost (Tuned)"] = xgb_model.predict(X_test)
    metrics.append(
        evaluate_model("XGBoost (Tuned)", y_test, test_preds["XGBoost (Tuned)"], raw_test, xgb_val_mae)
    )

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
    dnn_val_pred = dnn_model.predict(X_val, verbose=0).ravel()
    dnn_val_mae = float(mean_absolute_error(y_val, dnn_val_pred))
    test_preds["Keras DNN"] = dnn_model.predict(X_test, verbose=0).ravel()
    metrics.append(
        evaluate_model("Keras DNN", y_test, test_preds["Keras DNN"], raw_test, dnn_val_mae)
    )

    # 4. Level-1 Meta-Model: Ridge Stacking Ensemble (fitted on out-of-sample validation predictions)
    X_meta_val = pd.DataFrame({"xgb": xgb_val_pred, "dnn": dnn_val_pred})
    meta_model = Ridge().fit(X_meta_val, y_val)

    X_meta_test = pd.DataFrame({
        "xgb": test_preds["XGBoost (Tuned)"],
        "dnn": test_preds["Keras DNN"],
    })
    test_preds["Stacking Ensemble"] = meta_model.predict(X_meta_test)
    metrics.append(
        evaluate_model("Stacking Ensemble", y_test, test_preds["Stacking Ensemble"], raw_test, None)
    )
    print("(*fit on validation split)")

    selectable = [m for m in metrics if m["val_mae"] is not None]
    best_entry = min(selectable, key=lambda m: m["val_mae"])
    best_model_name = best_entry["model"]
    print(
        f"\nSelected primary model by Val MAE: {best_model_name} "
        f"(Val MAE: {best_entry['val_mae']:.2f}, Test MAE: {best_entry['mae']:.2f})"
    )
    print(f"Best XGBoost params: {xgb_grid.best_params_}")

    # Feature importance from Tuned XGBoost
    fi_df = (
        pd.DataFrame({"Feature": X_train.columns, "Importance_Pct": xgb_model.feature_importances_ * 100})
        .sort_values(by="Importance_Pct", ascending=False)
        .reset_index(drop=True)
    )
    print("\nTop-5 Feature Importances (XGBoost):")
    print(fi_df.head(5).to_string(index=False, float_format="%.1f%%"))

    # Save per-race predictions of the winning model for downstream reporting and plots
    raw_test["Predicted_Pos"] = np.round(test_preds[best_model_name], 2)
    raw_test["Predicted_Rank"] = (
        raw_test.groupby(["Season", "Round"])["Predicted_Pos"]
        .rank(method="first")
        .astype(int)
    )

    total_races = raw_test.groupby(["Season", "Round"]).ngroups
    fi_df.to_csv(os.path.join(DATA_DIR, "feature_importance.csv"), index=False)
    raw_test.to_csv(os.path.join(DATA_DIR, "test_predictions.csv"), index=False)
    with open(os.path.join(DATA_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_model_name,
                "models": metrics,
                "best_xgb_params": xgb_grid.best_params_,
                "cv_strategy": f"{N_CV_SPLITS}-fold expanding-window race-level TimeSeriesSplit",
                "test_races": total_races,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()