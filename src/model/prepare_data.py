"""
Zero-Leakage Data Preparation Pipeline for SMJE 3203 AI Mini Project (Group 4).

Loads local raw CSVs from data/raw/, explicitly parses timestamps, aggregates
plant-level AC_POWER across 22 inverters, merges with weather sensor readings,
engineers cyclical time features (hour_sin, hour_cos), performs a strict
chronological 70% / 15% / 15% split on Plant 1 without shuffling, and prepares
Plant 2 as a cross-plant stress-test dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

FEATURE_COLS = [
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "hour_sin",
    "hour_cos",
]
TARGET_COL = "AC_POWER"


def prepare_plant_dataframe(
    gen_csv: Path,
    weather_csv: Path,
    gen_dt_format: str,
    weather_dt_format: str,
) -> pd.DataFrame:
    """
    Load generation and weather CSVs for a plant, aggregate AC_POWER by DATE_TIME,
    inner-join with weather data, and engineer cyclical hour features.
    """
    gen_df = pd.read_csv(gen_csv)
    weather_df = pd.read_csv(weather_csv)

    gen_df["DATE_TIME"] = pd.to_datetime(gen_df["DATE_TIME"], format=gen_dt_format)
    weather_df["DATE_TIME"] = pd.to_datetime(
        weather_df["DATE_TIME"], format=weather_dt_format
    )

    # Track active inverters (AC_POWER > 0) alongside total reporting inverters
    gen_df["IS_ACTIVE"] = (gen_df["AC_POWER"] > 0).astype(int)

    plant_gen = (
        gen_df.groupby("DATE_TIME", as_index=False)
        .agg(
            AC_POWER=("AC_POWER", "sum"),
            INVERTER_COUNT=("SOURCE_KEY", "nunique"),
            ACTIVE_INVERTERS=("IS_ACTIVE", "sum"),
        )
    )

    weather_clean = weather_df[
        ["DATE_TIME", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]
    ].copy()

    merged = pd.merge(plant_gen, weather_clean, on="DATE_TIME", how="inner")
    merged = merged.sort_values("DATE_TIME").reset_index(drop=True)

    # Verify strict chronological ordering and absence of duplicates/NaNs
    if not merged["DATE_TIME"].is_monotonic_increasing:
        raise ValueError("Merged DATE_TIME is not monotonically increasing.")
    if merged["DATE_TIME"].duplicated().any():
        raise ValueError("Duplicate DATE_TIME entries detected after aggregation.")
    if merged.isna().any().any():
        raise ValueError("Unexpected NaN values found in merged dataset.")

    # Engineer cyclical time-of-day features from fractional hour
    fractional_hour = (
        merged["DATE_TIME"].dt.hour + merged["DATE_TIME"].dt.minute / 60.0
    )
    merged["hour_sin"] = np.sin(2.0 * np.pi * fractional_hour / 24.0)
    merged["hour_cos"] = np.cos(2.0 * np.pi * fractional_hour / 24.0)

    ordered_cols = [
        "DATE_TIME",
        *FEATURE_COLS,
        TARGET_COL,
        "INVERTER_COUNT",
        "ACTIVE_INVERTERS",
    ]
    return merged[ordered_cols]


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Perform a strict chronological split (70% Train / 15% Val / 15% Test)
    with zero shuffling and assert zero timestamp overlap.
    """
    n_total = len(df)
    train_end = int(n_total * train_ratio)
    val_end = int(n_total * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)

    # Strict zero-leakage assertions
    assert len(train_df) + len(val_df) + len(test_df) == n_total
    assert train_df["DATE_TIME"].max() < val_df["DATE_TIME"].min(), (
        "Temporal leakage detected between Train and Validation splits!"
    )
    assert val_df["DATE_TIME"].max() < test_df["DATE_TIME"].min(), (
        "Temporal leakage detected between Validation and Test splits!"
    )
    assert set(train_df["DATE_TIME"]).isdisjoint(set(val_df["DATE_TIME"]))
    assert set(val_df["DATE_TIME"]).isdisjoint(set(test_df["DATE_TIME"]))
    assert set(train_df["DATE_TIME"]).isdisjoint(set(test_df["DATE_TIME"]))

    return train_df, val_df, test_df


def format_split_info(name: str, split_df: pd.DataFrame, total_rows: int) -> dict:
    """Build printable and serializable summary statistics for a dataset split."""
    pct = len(split_df) / total_rows * 100.0
    start_ts = split_df["DATE_TIME"].min().strftime("%Y-%m-%d %H:%M:%S")
    end_ts = split_df["DATE_TIME"].max().strftime("%Y-%m-%d %H:%M:%S")
    daytime_rows = int((split_df["IRRADIATION"] > 0).sum())
    return {
        "split": name,
        "rows": int(len(split_df)),
        "percentage": round(pct, 2),
        "start_timestamp": start_ts,
        "end_timestamp": end_ts,
        "daytime_rows": daytime_rows,
        "nighttime_rows": int(len(split_df) - daytime_rows),
        "ac_power_mean_kw": round(float(split_df["AC_POWER"].mean()), 4),
        "ac_power_max_kw": round(float(split_df["AC_POWER"].max()), 4),
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("SolarBrain Zero-Leakage Data Preparation Pipeline")
    print("=" * 72)

    # 1. Prepare Plant 1 primary dataset (explicit DD-MM-YYYY HH:MM format for generation)
    p1_df = prepare_plant_dataframe(
        gen_csv=RAW_DIR / "Plant_1_Generation_Data.csv",
        weather_csv=RAW_DIR / "Plant_1_Weather_Sensor_Data.csv",
        gen_dt_format="%d-%m-%Y %H:%M",
        weather_dt_format="%Y-%m-%d %H:%M:%S",
    )
    print(f"\n[Plant 1] Aligned plant-aggregated rows: {len(p1_df):,}")
    print(
        f"[Plant 1] Full range: {p1_df['DATE_TIME'].min()} -> {p1_df['DATE_TIME'].max()}"
    )
    print(f"[Plant 1] Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")
    print(f"[Plant 1] Target: {TARGET_COL}")

    # 2. Strict chronological 70 / 15 / 15 split
    train_df, val_df, test_df = chronological_split(
        p1_df, train_ratio=0.70, val_ratio=0.15
    )

    split_summaries = [
        format_split_info("Train (70%)", train_df, len(p1_df)),
        format_split_info("Validation (15%)", val_df, len(p1_df)),
        format_split_info("Test Unseen (15%)", test_df, len(p1_df)),
    ]

    print("\n--- Chronological Split Verification (Zero Overlap Confirmed) ---")
    for info in split_summaries:
        print(
            f"  {info['split']:<18} | Rows: {info['rows']:>4} ({info['percentage']:>5.2f}%) "
            f"| {info['start_timestamp']} -> {info['end_timestamp']} "
            f"| Daytime: {info['daytime_rows']:>4}"
        )

    # 3. Prepare Plant 2 cross-plant stress-test dataset
    p2_df = prepare_plant_dataframe(
        gen_csv=RAW_DIR / "Plant_2_Generation_Data.csv",
        weather_csv=RAW_DIR / "Plant_2_Weather_Sensor_Data.csv",
        gen_dt_format="%Y-%m-%d %H:%M:%S",
        weather_dt_format="%Y-%m-%d %H:%M:%S",
    )
    p2_daytime = p2_df[p2_df["IRRADIATION"] > 0]
    p2_partial_dropout_ts = int((p2_daytime["ACTIVE_INVERTERS"] < 22).sum())
    p2_full_dropout_ts = int((p2_daytime["AC_POWER"] == 0).sum())
    print(f"\n[Plant 2] Aligned plant-aggregated rows: {len(p2_df):,}")
    print(
        f"[Plant 2] Full range: {p2_df['DATE_TIME'].min()} -> {p2_df['DATE_TIME'].max()}"
    )
    print(
        f"[Plant 2] Daytime timestamps (IRRADIATION > 0): {len(p2_daytime):,} "
        f"| Partial/full inverter dropout slots (<22 active): {p2_partial_dropout_ts:,} "
        f"| Complete zero-AC daytime slots: {p2_full_dropout_ts:,}"
    )

    # 4. Save processed CSVs and split audit metadata
    train_path = PROCESSED_DIR / "train.csv"
    val_path = PROCESSED_DIR / "val.csv"
    test_path = PROCESSED_DIR / "test_unseen.csv"
    plant2_path = PROCESSED_DIR / "plant2_eval.csv"
    meta_path = PROCESSED_DIR / "split_metadata.json"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    p2_df.to_csv(plant2_path, index=False)

    metadata = {
        "feature_columns": FEATURE_COLS,
        "target_column": TARGET_COL,
        "plant1_total_rows": int(len(p1_df)),
        "splits": split_summaries,
        "zero_overlap_verified": True,
        "plant2_eval": {
            "rows": int(len(p2_df)),
            "start_timestamp": p2_df["DATE_TIME"].min().strftime("%Y-%m-%d %H:%M:%S"),
            "end_timestamp": p2_df["DATE_TIME"].max().strftime("%Y-%m-%d %H:%M:%S"),
            "daytime_rows": int(len(p2_daytime)),
            "daytime_partial_or_full_dropout_rows": p2_partial_dropout_ts,
            "daytime_full_zero_ac_rows": p2_full_dropout_ts,
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nSaved processed files:")
    for p in [train_path, val_path, test_path, plant2_path, meta_path]:
        print(f"  - {p.relative_to(ROOT_DIR)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
