import os
import fastf1
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CACHE_DIR = "f1_cache"
OUTPUT_DIR = os.path.join("data", "processed")
SEASONS = [2023, 2024, 2025, 2026]
MAX_2026_ROUND = 4  # Benchmark cutoff matching the May 2026 study window
SMOOTHING_M = 5.0   # Bayesian smoothing weight for ordered target encoding
GRID_MIDPOINT = 10.5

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
    print("2. Engineering season-scoped pre-race features and filtering DNFs...")
    df = df.copy()
    df["Grid"] = pd.to_numeric(df["GridPosition"], errors="coerce")
    df["Position"] = pd.to_numeric(df["Position"], errors="coerce")
    df["Points"] = pd.to_numeric(df["Points"], errors="coerce").fillna(0.0)
    df["Is_Win"] = (df["Position"] == 1.0).astype(int)
    df = df.sort_values(by=["Season", "Round"]).reset_index(drop=True)

    min_season = df["Season"].min()

    # Strictly in-season pre-race driver metrics (reset every season)
    df["Driver_Points_PreRace"] = (
        df.groupby(["Season", "Abbreviation"])["Points"]
        .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
    )
    df["Driver_Wins_PreRace"] = (
        df.groupby(["Season", "Abbreviation"])["Is_Win"]
        .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
    )

    # Previous season driver totals used only as Round 1 standings prior
    prev_driver_pts = (
        df.groupby(["Season", "Abbreviation"])["Points"]
        .sum()
        .reset_index()
    )
    prev_driver_pts["Season"] += 1
    prev_driver_pts = prev_driver_pts.rename(columns={"Points": "Prev_Driver_Points"})
    df = df.merge(prev_driver_pts, on=["Season", "Abbreviation"], how="left")
    df["Prev_Driver_Points"] = df["Prev_Driver_Points"].fillna(0.0)

    df["Driver_Rank_Score"] = np.where(
        (df["Round"] == 1) & (df["Season"] > min_season),
        df["Prev_Driver_Points"],
        df["Driver_Points_PreRace"],
    )
    df["Driver_Standings_Pos"] = (
        df.groupby(["Season", "Round"])["Driver_Rank_Score"]
        .rank(ascending=False, method="min")
    )

    # Strictly in-season pre-race constructor metrics (1 row per team per race)
    team_stats = (
        df.groupby(["Season", "Round", "TeamName"])
        .agg(Points=("Points", "sum"), Is_Win=("Is_Win", "max"))
        .reset_index()
        .sort_values(by=["Season", "Round"])
    )
    team_stats["Constructor_Points_PreRace"] = (
        team_stats.groupby(["Season", "TeamName"])["Points"]
        .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
    )
    team_stats["Constructor_Wins_PreRace"] = (
        team_stats.groupby(["Season", "TeamName"])["Is_Win"]
        .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
    )

    prev_team_pts = (
        team_stats.groupby(["Season", "TeamName"])["Points"]
        .sum()
        .reset_index()
    )
    prev_team_pts["Season"] += 1
    prev_team_pts = prev_team_pts.rename(columns={"Points": "Prev_Team_Points"})
    team_stats = team_stats.merge(prev_team_pts, on=["Season", "TeamName"], how="left")
    team_stats["Prev_Team_Points"] = team_stats["Prev_Team_Points"].fillna(0.0)

    team_stats["Constructor_Rank_Score"] = np.where(
        (team_stats["Round"] == 1) & (team_stats["Season"] > min_season),
        team_stats["Prev_Team_Points"],
        team_stats["Constructor_Points_PreRace"],
    )
    team_stats["Constructor_Standings_Pos"] = (
        team_stats.groupby(["Season", "Round"])["Constructor_Rank_Score"]
        .rank(ascending=False, method="min")
    )

    df = df.merge(
        team_stats[
            [
                "Season",
                "Round",
                "TeamName",
                "Constructor_Points_PreRace",
                "Constructor_Wins_PreRace",
                "Constructor_Standings_Pos",
            ]
        ],
        on=["Season", "Round", "TeamName"],
        how="left",
    )

    # Filter out DNFs after pre-race championship standings are computed
    classified_mask = df["Status"].str.contains(r"Finished|\+|Lap", case=False, na=False, regex=True)
    df_clean = df[classified_mask].dropna(subset=["Position"]).copy()
    df_clean = df_clean.sort_values(by=["Season", "Round"]).reset_index(drop=True)

    # Sanity check across the 2025 -> 2026 season boundary
    sanity = df_clean[
        (df_clean["Abbreviation"] == "RUS")
        & (
            ((df_clean["Season"] == 2025) & (df_clean["Round"] == 24))
            | ((df_clean["Season"] == 2026) & (df_clean["Round"].isin([1, 2])))
        )
    ][
        [
            "Season",
            "Round",
            "Driver_Points_PreRace",
            "Driver_Standings_Pos",
            "Constructor_Points_PreRace",
            "Constructor_Standings_Pos",
        ]
    ]
    print("\n   [Sanity Check - RUS across 2025->2026 boundary]")
    print(sanity.to_string(index=False))
    print()

    return df_clean


def apply_ordered_target_encoding(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological race-level smoothed target encoding without within-train leakage."""
    df_train = df_train.copy()
    df_val = df_val.copy()
    df_test = df_test.copy()

    # Expanding global mean strictly prior to each race weekend in train
    race_global = (
        df_train.groupby(["Season", "Round"])["Position"]
        .agg(g_sum="sum", g_cnt="count")
        .reset_index()
        .sort_values(["Season", "Round"])
    )
    race_global["prior_g_sum"] = race_global["g_sum"].shift(1).cumsum().fillna(0.0)
    race_global["prior_g_cnt"] = race_global["g_cnt"].shift(1).cumsum().fillna(0.0)
    race_global["prior_global_mean"] = np.where(
        race_global["prior_g_cnt"] > 0,
        race_global["prior_g_sum"] / race_global["prior_g_cnt"],
        GRID_MIDPOINT,
    )

    train_global_mean = float(df_train["Position"].mean())

    for col in cat_cols:
        encoded_col = f"{col}_Encoded"

        # Within-train: aggregate by (Season, Round, col) so same-race rows never leak
        cat_race = (
            df_train.groupby(["Season", "Round", col])["Position"]
            .agg(c_sum="sum", c_cnt="count")
            .reset_index()
            .sort_values(["Season", "Round"])
        )
        cat_race["prior_c_sum"] = (
            cat_race.groupby(col)["c_sum"]
            .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
        )
        cat_race["prior_c_cnt"] = (
            cat_race.groupby(col)["c_cnt"]
            .transform(lambda s: s.shift(1).cumsum().fillna(0.0))
        )
        cat_race = cat_race.merge(
            race_global[["Season", "Round", "prior_global_mean"]],
            on=["Season", "Round"],
            how="left",
        )
        cat_race[encoded_col] = (
            cat_race["prior_c_sum"] + SMOOTHING_M * cat_race["prior_global_mean"]
        ) / (cat_race["prior_c_cnt"] + SMOOTHING_M)

        df_train = df_train.merge(
            cat_race[["Season", "Round", col, encoded_col]],
            on=["Season", "Round", col],
            how="left",
        )

        # Validation & test: use final smoothed statistics fitted strictly on train
        cat_totals = df_train.groupby(col)["Position"].agg(["sum", "count"])
        final_map = (cat_totals["sum"] + SMOOTHING_M * train_global_mean) / (
            cat_totals["count"] + SMOOTHING_M
        )
        df_val[encoded_col] = df_val[col].map(final_map).fillna(train_global_mean)
        df_test[encoded_col] = df_test[col].map(final_map).fillna(train_global_mean)

    return df_train, df_val, df_test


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
    df_train = df_clean[[k in train_keys for k in keys]].copy().reset_index(drop=True)
    df_val = df_clean[[k in val_keys for k in keys]].copy().reset_index(drop=True)
    df_test = df_clean[[k in test_keys for k in keys]].copy().reset_index(drop=True)

    # Keep unscaled test metadata and train race keys for reporting & time-aware CV
    df_train_meta = df_train[["Season", "Round"]].copy()
    df_test_readable = df_test[
        ["Season", "Round", "Circuit_Name", "Abbreviation", "TeamName", "Grid", "Position"]
    ].copy()

    print("4. Applying ordered target encoding and fitting StandardScaler strictly on train...")
    df_train, df_val, df_test = apply_ordered_target_encoding(
        df_train, df_val, df_test, ["TeamName", "Abbreviation", "Circuit_Name"]
    )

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

    df_train_meta.to_csv(os.path.join(OUTPUT_DIR, "train_meta.csv"), index=False)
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