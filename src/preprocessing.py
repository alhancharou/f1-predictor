import os
import fastf1
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CACHE_DIR = "f1_cache"
OUTPUT_DIR = os.path.join("data", "processed")
SEASONS = [2023, 2024, 2025, 2026]
MAX_2026_ROUND = 4  # Benchmark cutoff matching the May 2026 study window

FEATURES = [
    "Grid",
    "Driver_Standings_Pos",
    "Constructor_Standings_Pos",
    "Abbreviation_Encoded",
    "TeamName_Encoded",
    "Circuit_Name_Encoded",
    "Driver_Points_PreRace",
    "Constructor_Points_PreRace",
    "Driver_Wins_PreRace",
    "Constructor_Wins_PreRace",
]


def load_race_results() -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_DIR)

    all_results = []
    print(f"1. Loading FastF1 race results (2023-2025 + 2026 R1-R{MAX_2026_ROUND})...")

    for year in SEASONS:
        schedule = fastf1.get_event_schedule(year)
        for _, event in schedule.iterrows():
            round_num = int(event["RoundNumber"])
            if event["EventFormat"] == "testing" or round_num <= 0:
                continue
            if year == 2026 and round_num > MAX_2026_ROUND:
                continue
            try:
                session = fastf1.get_session(year, event["EventName"], "R")
                session.load(laps=False, telemetry=False, weather=False, messages=False)
                results = session.results.copy()
                results["Season"] = year
                results["Round"] = round_num
                results["Circuit_Name"] = event["EventName"]
                all_results.append(results)
            except Exception as exc:
                print(f"   [WARN] Skipped {year} R{round_num} ({event['EventName']}): {exc}")

    return pd.concat(all_results, ignore_index=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("2. Cleaning DNF entries and engineering leak-free pre-race features...")
    df["Grid"] = pd.to_numeric(df["GridPosition"], errors="coerce")
    df["Position"] = pd.to_numeric(df["Position"], errors="coerce")
    df["Points"] = pd.to_numeric(df["Points"], errors="coerce").fillna(0.0)

    classified_mask = df["Status"].str.contains(r"Finished|\+|Lap", case=False, na=False, regex=True)
    df_clean = df[classified_mask].dropna(subset=["Position"]).copy()
    df_clean = df_clean.sort_values(by=["Season", "Round"]).reset_index(drop=True)

    # Leak-free cumulative driver metrics (shifted by 1 race)
    df_clean["Driver_Points_PreRace"] = (
        df_clean.groupby("Abbreviation")["Points"]
        .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
    )
    df_clean["Is_Win"] = (df_clean["Position"] == 1.0).astype(int)
    df_clean["Driver_Wins_PreRace"] = (
        df_clean.groupby("Abbreviation")["Is_Win"]
        .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
    )

    # Leak-free cumulative constructor metrics
    team_stats = (
        df_clean.groupby(["Season", "Round", "TeamName"])
        .agg({"Points": "sum", "Is_Win": "max"})
        .reset_index()
    )
    team_stats["Constructor_Points_PreRace"] = (
        team_stats.groupby("TeamName")["Points"]
        .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
    )
    team_stats["Constructor_Wins_PreRace"] = (
        team_stats.groupby("TeamName")["Is_Win"]
        .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
    )

    df_clean = df_clean.merge(
        team_stats[
            ["Season", "Round", "TeamName", "Constructor_Points_PreRace", "Constructor_Wins_PreRace"]
        ],
        on=["Season", "Round", "TeamName"],
        how="left",
    )

    # Cold-start mitigation: inherit 2025 season totals as baseline for 2026 Round 1
    pts_2025_drivers = df_clean[df_clean["Season"] == 2025].groupby("Abbreviation")["Points"].sum()
    pts_2025_teams = df_clean[df_clean["Season"] == 2025].groupby("TeamName")["Points"].sum()

    r1_2026 = (df_clean["Season"] == 2026) & (df_clean["Round"] == 1)
    df_clean.loc[r1_2026, "Driver_Points_PreRace"] = (
        df_clean.loc[r1_2026, "Abbreviation"].map(pts_2025_drivers).fillna(0.0)
    )
    df_clean.loc[r1_2026, "Constructor_Points_PreRace"] = (
        df_clean.loc[r1_2026, "TeamName"].map(pts_2025_teams).fillna(0.0)
    )

    df_clean["Driver_Standings_Pos"] = (
        df_clean.groupby(["Season", "Round"])["Driver_Points_PreRace"]
        .rank(ascending=False, method="min")
    )
    df_clean["Constructor_Standings_Pos"] = (
        df_clean.groupby(["Season", "Round"])["Constructor_Points_PreRace"]
        .rank(ascending=False, method="min")
    )

    return df_clean


def split_encode_and_save(df_clean: pd.DataFrame) -> None:
    print("3. Splitting chronologically by complete race weekends (70/15/15)...")
    races = (
        df_clean[["Season", "Round"]]
        .drop_duplicates()
        .sort_values(["Season", "Round"])
        .reset_index(drop=True)
    )
    n_races = len(races)
    train_end = round(n_races * 0.70)
    val_end = round(n_races * 0.85)

    train_keys = set(map(tuple, races.iloc[:train_end].values))
    val_keys = set(map(tuple, races.iloc[train_end:val_end].values))
    test_keys = set(map(tuple, races.iloc[val_end:].values))

    keys = list(zip(df_clean["Season"], df_clean["Round"]))
    df_train = df_clean[[k in train_keys for k in keys]].copy()
    df_val = df_clean[[k in val_keys for k in keys]].copy()
    df_test = df_clean[[k in test_keys for k in keys]].copy()

    # Keep unscaled test metadata for reporting and plots
    df_test_readable = df_test[["Season", "Round", "Circuit_Name", "Abbreviation", "TeamName", "Grid", "Position"]].copy()

    print("4. Fitting target encodings and StandardScaler strictly on train set...")
    global_mean = df_train["Position"].mean()
    for col in ["TeamName", "Abbreviation", "Circuit_Name"]:
        mean_map = df_train.groupby(col)["Position"].mean()
        for split_df in (df_train, df_val, df_test):
            split_df[f"{col}_Encoded"] = split_df[col].map(mean_map).fillna(global_mean)

    for col in FEATURES:
        median_val = df_train[col].median()
        for split_df in (df_train, df_val, df_test):
            split_df[col] = split_df[col].fillna(median_val)

    scaler = StandardScaler()
    df_train[FEATURES] = scaler.fit_transform(df_train[FEATURES])
    df_val[FEATURES] = scaler.transform(df_val[FEATURES])
    df_test[FEATURES] = scaler.transform(df_test[FEATURES])

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    artifacts = {
        "X_train": df_train[FEATURES],
        "y_train": df_train["Position"],
        "X_val": df_val[FEATURES],
        "y_val": df_val["Position"],
        "X_test": df_test[FEATURES],
        "y_test": df_test["Position"],
    }
    for name, data in artifacts.items():
        data.to_csv(os.path.join(OUTPUT_DIR, f"{name}.csv"), index=False)

    df_test_readable.to_csv(os.path.join(OUTPUT_DIR, "test_raw_readable.csv"), index=False)
    print(
        f"Done! Saved datasets to {OUTPUT_DIR}/ "
        f"(Train: {len(df_train)} rows / {len(train_keys)} races, "
        f"Val: {len(df_val)} rows / {len(val_keys)} races, "
        f"Test: {len(df_test)} rows / {len(test_keys)} races)."
    )


if __name__ == "__main__":
    raw_df = load_race_results()
    clean_df = engineer_features(raw_df)
    split_encode_and_save(clean_df)