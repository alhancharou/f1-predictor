# F1 Race Outcome Predictive System

End-to-end machine learning pipeline for forecasting Formula 1 finishing positions from strictly pre-race historical data (2023–2026 seasons), built with the **FastF1 API**, **XGBoost**, **Keras/TensorFlow**, and a **Ridge Stacking Ensemble**.

## Key Results

Evaluated on a strictly chronological, race-level holdout set of **11 complete Grand Prix weekends** spanning the end of 2025 and the 2026 regulation change (**193 classified race entries**):

| Model | MAE (Positions) | RMSE | Spearman Rank Corr. |
| :--- | :---: | :---: | :---: |
| Linear Regression (Baseline) | 2.41 | 3.04 | 0.822 |
| Keras Deep Neural Network (Dropout 0.2) | 2.85 | 3.38 | 0.789 |
| Tuned XGBoost (`max_depth=3`, `lr=0.1`) | 2.37 | 2.94 | 0.824 |
| **Stacking Ensemble (Ridge Meta-Learner)** | **2.36** | **2.96** | **0.824** |

* **Podium (Top-3) Prediction Accuracy:** **72.7%** (24 of 33 podium finishers correctly identified across the 11 test races).

![Model MAE Comparison](assets/model_comparison_mae.png)

## Engineering & Modeling Highlights

* **Zero Data Leakage:** All cumulative championship metrics (`Driver_Points_PreRace`, `Constructor_Points_PreRace`, win counts, and championship standings) are computed using `.shift(1)` prior to race start. Target encodings (`TeamName`, `Abbreviation`, `Circuit_Name`) and `StandardScaler` are fitted exclusively on the training split.
* **Complete-Race Chronological Split (70 / 15 / 15):** Data is partitioned by full Grand Prix weekends (52 train / 11 validation / 11 test races; 1,288 classified finishes after filtering DNFs) so no single race is ever split across train and test sets.
* **Cold-Start Mitigation Across Seasons:** To prevent the model from losing team hierarchy knowledge when championship points reset to zero at Round 1 of 2026, end-of-2025 constructor and driver point totals are propagated as initial pre-race priors.
* **Stacking Architecture:** Combines a shallow, regularized gradient-boosted tree regressor (**XGBoost**, tuned via `GridSearchCV`) with a 4-layer **Keras DNN** (`64 -> Dropout(0.2) -> 32 -> 1`) via a **Ridge Regression** meta-learner trained on out-of-sample validation predictions.

## Feature Importance & Concept Drift Analysis

Tree-based feature attribution confirms that constructor competitiveness (**56.1%**) and qualifying grid position (**12.8%**) dominate race finish outcomes:

![XGBoost Feature Importance](assets/feature_importance.png)

Evaluating predictions across the **2026 technical regulation shift** (using Max Verstappen as a case study) shows that the ensemble adapts to sudden performance shifts rather than naively extrapolating 2025 dominance:

![Max Verstappen Concept Drift Case Study](assets/verstappen_case_study.png)

## Project Structure

```text
f1-predictor/
├── assets/                 # Generated evaluation & analysis figures
├── data/processed/         # Ready-to-run train/val/test snapshot (2023–2026 R4)
├── docs/                   # Original academic research report (Polish, PDF)
├── src/
│   ├── preprocessing.py    # FastF1 ingestion, leak-free feature engineering, splitting
│   ├── modeling.py         # Baseline, XGBoost, Keras DNN, Ridge stacking & metrics
│   └── visualize.py        # Chart generation directly from saved model artifacts
├── requirements.txt
└── README.md
```

## Quickstart

Clone the repository and install dependencies:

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

The original 19-page academic report (including EDA across all 26 candidate features, hyperparameter experiments, and literature references) is available in [`docs/F1_Race_Prediction_Report_PL.pdf`](docs/F1_Race_Prediction_Report_PL.pdf).

> **Note:** Minor metric improvements in this repository (Stacking MAE `2.36` vs. `2.37` in the original May 2026 report) stem from refactoring the chronological split to partition strictly by complete race weekends rather than row indices.

## Author

**Aliaksei Hancharou** — B.S. Applied Computer Science (Data Engineering & Multimedia), Warsaw University of Technology.