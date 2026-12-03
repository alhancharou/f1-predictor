# F1 Race Outcome Predictive System

An end-to-end machine learning project for forecasting Formula 1 race finishing positions using strictly pre-race historical data (**2023–2025 seasons and 2026 Rounds 1–4**). The project explores leak-free feature engineering, time-aware validation, model comparison across tabular and neural architectures, and robustness under technical regulation changes (**Concept Drift**).

**Tech Stack:** Python, FastF1, Pandas, NumPy, Scikit-learn, XGBoost, Keras/TensorFlow, Matplotlib, Seaborn.

## Key Results

Evaluated on a strictly chronological, race-level holdout set of **11 complete Grand Prix weekends** spanning the end of 2025 (`R18–R24`) and the 2026 regulation change (`R1–R4`, **193 classified finishes**):

| Model | Val MAE | Test MAE (Positions) | Test RMSE | Spearman Corr. | Top-3 Podium Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Linear Regression (Baseline) | 2.55 | 2.28 | 2.84 | 0.834 | 66.7% (22/33) |
| **XGBoost (Tuned: `max_depth=3`, `lr=0.05`)** | **2.54** | **2.25** | **2.87** | **0.832** | **66.7% (22/33)** |
| Keras DNN (`64 -> Dropout(0.2) -> 32 -> 1`) | 2.60 | 2.37 | 3.00 | 0.821 | 66.7% (22/33) |
| Stacking Ensemble (Ridge Meta-Learner) | *fit on val* | 2.29 | 2.88 | 0.830 | 66.7% (22/33) |

* **Key Takeaway:** After eliminating temporal and target-encoding leakage, the regularized **Tuned XGBoost** regressor achieved the lowest error on both validation (`2.54`) and test (`2.25`) splits, outperforming the more complex Keras DNN (`2.37`) and Ridge Stacking Ensemble (`2.29`) on ~900 tabular training rows.

![Model MAE Comparison](assets/model_comparison_mae.png)

## Methodology & Leakage Prevention

* **Season-Scoped Pre-Race Features:** Cumulative points, win counts, and championship standings are reset at the start of every season and computed with `.shift(1)` prior to filtering DNFs, ensuring zero post-race leakage.
* **Consistent Cold-Start Priors:** At Round 1 of each new season (`2024–2026`), cumulative point counters start cleanly at `0`, while initial driver and constructor championship ranks inherit the prior season's final standings so models retain baseline hierarchy without distorting point scales.
* **Chronological Ordered Target Encoding:** Within the training split, categorical features (`TeamName`, `Abbreviation`, `Circuit_Name`) are encoded using strictly prior race weekends (`< t`) with Bayesian smoothing (`m = 5.0`), preventing within-train target leakage. Validation and test sets use the final smoothed encodings fitted strictly on `train`.
* **Time-Aware Validation & Complete-Race Split (70 / 15 / 15):** The 74 Grand Prix weekends (1,288 classified entries) are partitioned chronologically by complete races (`52 train / 11 validation / 11 test`). XGBoost hyperparameters are tuned via **4-fold race-level expanding-window cross-validation** (`TimeSeriesSplit`) rather than random K-Fold.

## Feature Importance & Concept Drift Analysis

Tree-based attribution confirms that in-season constructor competitiveness (**55.3%**), current driver standings (**13.7%**), and qualifying grid position (**9.6%**) drive finishing order:

![XGBoost Feature Importance](assets/feature_importance.png)

Evaluating the primary model (**Tuned XGBoost**) across the **2026 technical regulation shift** (using Max Verstappen as a case study) shows that predictions adapt to sudden team performance changes rather than extrapolating 2025 dominance:

![Max Verstappen Concept Drift Case Study](assets/verstappen_case_study.png)

## Scope & Limitations

* **Classified Finishers Only (DNFs Excluded):** Mechanical retirements and crash DNFs are filtered out during target preparation; the model predicts expected finishing order conditional on completing/classifying in the race rather than retirement probability.
* **Race Sessions Only:** Championship points and pre-race standings are aggregated from Grand Prix race sessions (`'R'`), excluding Sprint sessions (`'S'`).
* **Dataset Window:** Fixed to seasons `2023–2025` plus `2026 Rounds 1–4` (`74` weekends) to maintain benchmark reproducibility with the original May 2026 study.

## Project Structure

```text
f1-predictor/
├── assets/                 # Evaluation & case-study figures generated from model outputs
├── data/processed/         # Ready-to-run train/val/test snapshot (2023–2026 R4)
├── docs/                   # Original academic research report (Polish, PDF)
├── src/
│   ├── preprocessing.py    # FastF1 ingestion, leak-free feature engineering, splitting
│   ├── modeling.py         # Expanding-window CV, model training, evaluation & exports
│   └── visualize.py        # Chart generation directly from saved model artifacts
├── requirements.txt
└── README.md
```

## Quickstart

Clone the repository and install dependencies (tested on Python 3.12):

```bash
git clone [https://github.com/alhancharou/f1-predictor.git](https://github.com/alhancharou/f1-predictor.git)
cd f1-predictor
pip install -r requirements.txt
```

Run model training and regenerate plots immediately using the included processed dataset (~15 seconds):

```bash
python src/modeling.py
python src/visualize.py
```

*(Optional)* Re-fetch raw race sessions from FastF1 and rebuild the dataset from scratch:

```bash
python src/preprocessing.py
```

## Full Research Report (Polish)

The original 19-page academic report (covering EDA across all 26 candidate features, hyperparameter experiments, and literature review) is available in [`docs/F1_Race_Prediction_Report_PL.pdf`](docs/F1_Race_Prediction_Report_PL.pdf).

> **Post-Defense Audit Note:** Following the May 2026 academic submission (Stacking MAE `2.37`), the repository underwent a methodological audit to enforce season-scoped point resets, race-level chronological target encoding, complete-race splitting, and expanding-window cross-validation. These fixes eliminated subtle leakage and scale drift, improving holdout MAE to `2.25` (Tuned XGBoost).

## Author

**Aliaksei Hancharou** — B.S. Applied Computer Science (Data Engineering & Multimedia), Warsaw University of Technology.