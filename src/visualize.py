import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_DIR = os.path.join("data", "processed")
ASSETS_DIR = "assets"

FEATURE_LABELS = {
    "Constructor_Standings_Pos": "Constructor Standings",
    "Grid": "Starting Grid Position",
    "Abbreviation_Encoded": "Driver Historical Pace (Encoded)",
    "Driver_Standings_Pos": "Driver Standings",
    "Circuit_Name_Encoded": "Circuit Profile (Encoded)",
    "TeamName_Encoded": "Team Historical Pace (Encoded)",
    "Driver_Points_PreRace": "Driver Pre-Race Points",
    "Constructor_Points_PreRace": "Constructor Pre-Race Points",
    "Driver_Wins_PreRace": "Driver Pre-Race Wins",
    "Constructor_Wins_PreRace": "Constructor Pre-Race Wins",
}


def plot_model_comparison(metrics_data: dict) -> None:
    df = pd.DataFrame(metrics_data["models"])
    palette = ["#9e9e9e", "#2e7d32", "#1565c0", "#c62828"]

    y_min = max(0.0, round(df["mae"].min() - 0.35, 1))
    y_max = round(df["mae"].max() + 0.18, 2)

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(data=df, x="model", y="mae", hue="model", palette=palette, legend=False)
    ax.set_title("Test Set MAE Comparison (Chronological Split: 2025–2026)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Mean Absolute Error (Positions)", fontsize=11)
    ax.set_ylim(y_min, y_max)

    for patch, val in zip(ax.patches, df["mae"]):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            val + 0.015,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "model_comparison_mae.png"), dpi=300)
    plt.close()


def plot_feature_importance(fi_df: pd.DataFrame) -> None:
    top5 = fi_df.head(5).copy()
    top5["Label"] = top5["Feature"].map(lambda c: FEATURE_LABELS.get(c, c))

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(data=top5, x="Importance_Pct", y="Label", hue="Label", palette="viridis", legend=False)
    ax.set_title("Top-5 Feature Importances (Tuned XGBoost)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Relative Feature Weight (%)", fontsize=11)
    ax.set_ylabel("")
    ax.set_xlim(0, top5["Importance_Pct"].max() + 9)

    for i, val in enumerate(top5["Importance_Pct"]):
        ax.text(val + 0.8, i, f"{val:.1f}%", va="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "feature_importance.png"), dpi=300)
    plt.close()


def plot_verstappen_case_study(preds_df: pd.DataFrame, best_model: str) -> None:
    ver = preds_df[preds_df["Abbreviation"] == "VER"].sort_values(["Season", "Round"]).copy()
    ver["Race_Label"] = ver.apply(lambda r: f"{str(int(r['Season']))[-2:]}-R{int(r['Round'])}", axis=1)

    x = np.arange(len(ver))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, ver["Position"], width, label="Actual Finish", color="#1f77b4")
    ax.bar(x + width / 2, ver["Predicted_Rank"], width, label=f"Predicted Rank ({best_model})", color="#ff7f0e")

    ax.set_title("Concept Drift Case Study: Max Verstappen (End of 2025 vs. 2026 Regulations)", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Finishing Position (Lower = Better)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(ver["Race_Label"], fontsize=10)
    ax.legend(fontsize=11, loc="lower left")

    max_pos = int(max(ver["Position"].max(), ver["Predicted_Rank"].max()))
    ax.set_yticks(np.arange(1, max_pos + 2, 1))
    ax.set_ylim(max_pos + 1, 0)

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "verstappen_case_study.png"), dpi=300)
    plt.close()


def main() -> None:
    sns.set_theme(style="whitegrid")
    os.makedirs(ASSETS_DIR, exist_ok=True)

    with open(os.path.join(DATA_DIR, "metrics_summary.json"), "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    fi_df = pd.read_csv(os.path.join(DATA_DIR, "feature_importance.csv"))
    preds_df = pd.read_csv(os.path.join(DATA_DIR, "test_predictions.csv"))

    plot_model_comparison(metrics_data)
    plot_feature_importance(fi_df)
    plot_verstappen_case_study(preds_df, metrics_data["best_model"])
    print(f"Saved 3 charts to {ASSETS_DIR}/ (primary model: {metrics_data['best_model']})")


if __name__ == "__main__":
    main()