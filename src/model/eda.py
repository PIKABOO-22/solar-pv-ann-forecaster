"""
Exploratory Data Analysis (EDA) for SMJE 3203 AI Mini Project.

Inspects the four raw Kaggle Solar Power Generation CSVs in data/raw/
and writes a structured markdown report to docs/eda_summary.md.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
REPORT_PATH = ROOT_DIR / "docs" / "eda_summary.md"

DATASETS = [
    {
        "name": "Plant 1 Generation",
        "filename": "Plant_1_Generation_Data.csv",
        "plant": "Plant 1",
        "kind": "generation",
        "dt_format": "%d-%m-%Y %H:%M",
        "dt_format_label": "`DD-MM-YYYY HH:MM` (e.g., `15-05-2020 00:00`)",
    },
    {
        "name": "Plant 1 Weather Sensor",
        "filename": "Plant_1_Weather_Sensor_Data.csv",
        "plant": "Plant 1",
        "kind": "weather",
        "dt_format": "%Y-%m-%d %H:%M:%S",
        "dt_format_label": "`YYYY-MM-DD HH:MM:SS` (e.g., `2020-05-15 00:00:00`)",
    },
    {
        "name": "Plant 2 Generation",
        "filename": "Plant_2_Generation_Data.csv",
        "plant": "Plant 2",
        "kind": "generation",
        "dt_format": "%Y-%m-%d %H:%M:%S",
        "dt_format_label": "`YYYY-MM-DD HH:MM:SS` (e.g., `2020-05-15 00:00:00`)",
    },
    {
        "name": "Plant 2 Weather Sensor",
        "filename": "Plant_2_Weather_Sensor_Data.csv",
        "plant": "Plant 2",
        "kind": "weather",
        "dt_format": "%Y-%m-%d %H:%M:%S",
        "dt_format_label": "`YYYY-MM-DD HH:MM:SS` (e.g., `2020-05-15 00:00:00`)",
    },
]


def load_dataset(meta: dict) -> pd.DataFrame:
    """Load a CSV file and parse DATE_TIME using its known format."""
    path = RAW_DIR / meta["filename"]
    df = pd.read_csv(path)
    df["DATE_TIME_RAW"] = df["DATE_TIME"].astype(str)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"], format=meta["dt_format"])
    return df


def compute_missing_15min_intervals(df: pd.DataFrame) -> tuple[int, int, list[str]]:
    """Return (expected_slots, missing_slots, sample_missing_timestamps)."""
    start = df["DATE_TIME"].min()
    end = df["DATE_TIME"].max()
    expected = pd.date_range(start=start, end=end, freq="15min")
    actual = pd.DatetimeIndex(df["DATE_TIME"].unique())
    missing = expected.difference(actual)
    sample = [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in missing[:10]]
    return len(expected), len(missing), sample


def summarize_numeric_column(series: pd.Series) -> dict[str, float]:
    """Compute min, max, mean, median, and percentage of zero values."""
    total = len(series)
    zero_pct = (series == 0).sum() / total * 100.0 if total else 0.0
    return {
        "min": float(series.min()),
        "max": float(series.max()),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "zero_pct": float(zero_pct),
    }


def analyze_merge(
    gen_df: pd.DataFrame, weather_df: pd.DataFrame, plant_name: str
) -> dict[str, object]:
    """Compare inverter-level and plant-aggregated merges on DATE_TIME."""
    gen_ts = set(gen_df["DATE_TIME"].unique())
    weather_ts = set(weather_df["DATE_TIME"].unique())
    common_ts = gen_ts & weather_ts
    gen_only_ts = gen_ts - weather_ts
    weather_only_ts = weather_ts - gen_ts

    # Inverter-level inner merge
    merged_inv = pd.merge(
        gen_df,
        weather_df.drop(columns=["PLANT_ID", "SOURCE_KEY", "DATE_TIME_RAW"]),
        on="DATE_TIME",
        how="inner",
    )

    # Plant-aggregated (sum DC_POWER, AC_POWER, DAILY_YIELD; mean TOTAL_YIELD or sum)
    plant_gen = (
        gen_df.groupby("DATE_TIME", as_index=False)
        .agg(
            INVERTER_COUNT=("SOURCE_KEY", "nunique"),
            DC_POWER=("DC_POWER", "sum"),
            AC_POWER=("AC_POWER", "sum"),
            DAILY_YIELD=("DAILY_YIELD", "sum"),
            TOTAL_YIELD=("TOTAL_YIELD", "sum"),
        )
    )
    merged_plant = pd.merge(
        plant_gen,
        weather_df.drop(columns=["PLANT_ID", "SOURCE_KEY", "DATE_TIME_RAW"]),
        on="DATE_TIME",
        how="inner",
    )

    return {
        "plant": plant_name,
        "gen_rows": len(gen_df),
        "weather_rows": len(weather_df),
        "gen_unique_ts": len(gen_ts),
        "weather_unique_ts": len(weather_ts),
        "common_ts": len(common_ts),
        "gen_only_ts": len(gen_only_ts),
        "weather_only_ts": len(weather_only_ts),
        "merged_inv_rows": len(merged_inv),
        "dropped_gen_rows": len(gen_df) - len(merged_inv),
        "plant_agg_rows": len(plant_gen),
        "merged_plant_rows": len(merged_plant),
        "dropped_plant_ts": len(plant_gen) - len(merged_plant),
        "dropped_weather_ts": len(weather_df) - len(merged_plant),
        "inv_dc_mean": float(merged_inv["DC_POWER"].mean()),
        "inv_ac_mean": float(merged_inv["AC_POWER"].mean()),
        "plant_dc_mean": float(merged_plant["DC_POWER"].mean()),
        "plant_ac_mean": float(merged_plant["AC_POWER"].mean()),
        "plant_dc_max": float(merged_plant["DC_POWER"].max()),
        "plant_ac_max": float(merged_plant["AC_POWER"].max()),
    }


def main() -> None:
    loaded: dict[str, pd.DataFrame] = {}
    lines: list[str] = [
        "# Exploratory Data Analysis (EDA) Summary",
        "",
        "Generated by `src/model/eda.py` from the raw CSVs in `data/raw/`.",
        "",
        "## 1. Dataset Overview (Rows, Columns, Types & Date Ranges)",
        "",
    ]

    for meta in DATASETS:
        df = load_dataset(meta)
        loaded[meta["filename"]] = df
        dtypes_str = ", ".join(
            f"`{col}` ({dtype})"
            for col, dtype in df.drop(columns=["DATE_TIME_RAW"]).dtypes.items()
        )
        start_dt = df["DATE_TIME"].min().strftime("%Y-%m-%d %H:%M:%S")
        end_dt = df["DATE_TIME"].max().strftime("%Y-%m-%d %H:%M:%S")
        lines.extend(
            [
                f"### {meta['name']} (`{meta['filename']}`)",
                f"- **Row count:** {len(df):,}",
                f"- **Column count:** {df.shape[1] - 1}",
                f"- **Columns & dtypes:** {dtypes_str}",
                f"- **Date range:** `{start_dt}` to `{end_dt}`",
                f"- **Raw timestamp format:** {meta['dt_format_label']}",
                "",
            ]
        )

    lines.extend(
        [
            "## 2. Timestamp Formats, Missing 15-Minute Intervals, Missing Values & Duplicates",
            "",
            "> **Format Difference Note:** `Plant_1_Generation_Data.csv` uses `DD-MM-YYYY HH:MM` (day-first, no seconds), whereas the other three files use ISO-like `YYYY-MM-DD HH:MM:SS`. Parsing `Plant_1_Generation_Data.csv` without specifying `format='%d-%m-%Y %H:%M'` or `dayfirst=True` will fail or misparse dates.",
            "",
            "| Dataset | Expected 15-min Slots | Present Unique Timestamps | Missing 15-min Slots | Total Missing Values (NaNs) | Duplicate `(DATE_TIME, SOURCE_KEY)` | Duplicate `DATE_TIME` (overall) | Unique `SOURCE_KEY` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    missing_samples: list[tuple[str, list[str]]] = []
    for meta in DATASETS:
        df = loaded[meta["filename"]]
        expected_slots, missing_slots, sample_missing = compute_missing_15min_intervals(df)
        unique_ts = df["DATE_TIME"].nunique()
        total_nans = int(df.drop(columns=["DATE_TIME_RAW"]).isna().sum().sum())
        dup_pair = int(df.duplicated(subset=["DATE_TIME", "SOURCE_KEY"]).sum())
        dup_ts = int(df.duplicated(subset=["DATE_TIME"]).sum())
        unique_sources = int(df["SOURCE_KEY"].nunique())
        lines.append(
            f"| {meta['name']} | {expected_slots:,} | {unique_ts:,} | {missing_slots:,} | {total_nans:,} | {dup_pair:,} | {dup_ts:,} | {unique_sources:,} |"
        )
        if sample_missing:
            missing_samples.append((meta["name"], sample_missing))

    lines.append("")
    if missing_samples:
        lines.append("**Sample missing 15-minute timestamps (first 10 per dataset):**")
        for name, samples in missing_samples:
            lines.append(f"- **{name}:** {', '.join(f'`{s}`' for s in samples)}")
        lines.append("")

    # Section 3: Summary Statistics & Scaling Anomalies
    lines.extend(
        [
            "## 3. Summary Statistics & Scaling Anomalies",
            "",
            "| Dataset | Feature | Min | Max | Mean | Median | % Zero Values |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    stats_by_file: dict[str, dict[str, dict[str, float]]] = {}
    for meta in DATASETS:
        df = loaded[meta["filename"]]
        cols = (
            ["DC_POWER", "AC_POWER"]
            if meta["kind"] == "generation"
            else ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]
        )
        stats_by_file[meta["filename"]] = {}
        for col in cols:
            s = summarize_numeric_column(df[col])
            stats_by_file[meta["filename"]][col] = s
            lines.append(
                f"| {meta['name']} | `{col}` | {s['min']:,.4f} | {s['max']:,.4f} | {s['mean']:,.4f} | {s['median']:,.4f} | {s['zero_pct']:.2f}% |"
            )

    p1_gen = loaded["Plant_1_Generation_Data.csv"]
    p2_gen = loaded["Plant_2_Generation_Data.csv"]
    p1_nonzero = p1_gen[p1_gen["AC_POWER"] > 0]
    p2_nonzero = p2_gen[p2_gen["AC_POWER"] > 0]
    p1_ratio = (p1_nonzero["DC_POWER"] / p1_nonzero["AC_POWER"]).median()
    p2_ratio = (p2_nonzero["DC_POWER"] / p2_nonzero["AC_POWER"]).median()

    lines.extend(
        [
            "",
            "### Flagged Scaling Anomaly: Plant 1 vs. Plant 2 (`DC_POWER` vs. `AC_POWER`)",
            f"- **Plant 1 (`AC_POWER > 0`) median `DC_POWER / AC_POWER` ratio:** `{p1_ratio:.4f}` (DC_POWER max = `{stats_by_file['Plant_1_Generation_Data.csv']['DC_POWER']['max']:,.2f}`, AC_POWER max = `{stats_by_file['Plant_1_Generation_Data.csv']['AC_POWER']['max']:,.2f}`). Plant 1 `DC_POWER` appears to be recorded in **Watts** (or scaled by 10×) while `AC_POWER` is in **kW** (or ~10× smaller), yielding a ~10.2× ratio.",
            f"- **Plant 2 (`AC_POWER > 0`) median `DC_POWER / AC_POWER` ratio:** `{p2_ratio:.4f}` (DC_POWER max = `{stats_by_file['Plant_2_Generation_Data.csv']['DC_POWER']['max']:,.2f}`, AC_POWER max = `{stats_by_file['Plant_2_Generation_Data.csv']['AC_POWER']['max']:,.2f}`). Both `DC_POWER` and `AC_POWER` in Plant 2 are on the same unit scale (~1.02× ratio, consistent with ~98% inverter efficiency).",
            "- **Modeling Implication:** Do **not** blindly pool raw `DC_POWER` across Plant 1 and Plant 2 without unit normalization. Also, `AC_POWER` is our primary forecasting target (consistent kW-scale across both plants, though Plant 1 and Plant 2 should be modeled/evaluated carefully).",
            "",
        ]
    )

    # Section 4: Merge Check (Generation + Weather on DATE_TIME)
    p1_merge = analyze_merge(
        loaded["Plant_1_Generation_Data.csv"],
        loaded["Plant_1_Weather_Sensor_Data.csv"],
        "Plant 1",
    )
    p2_merge = analyze_merge(
        loaded["Plant_2_Generation_Data.csv"],
        loaded["Plant_2_Weather_Sensor_Data.csv"],
        "Plant 2",
    )

    lines.extend(
        [
            "## 4. Merge Check (`Generation` + `Weather` on `DATE_TIME`)",
            "",
            "| Metric | Plant 1 | Plant 2 |",
            "|---|---:|---:|",
            f"| Generation rows (raw) | {p1_merge['gen_rows']:,} | {p2_merge['gen_rows']:,} |",
            f"| Weather rows (raw) | {p1_merge['weather_rows']:,} | {p2_merge['weather_rows']:,} |",
            f"| Generation unique timestamps | {p1_merge['gen_unique_ts']:,} | {p2_merge['gen_unique_ts']:,} |",
            f"| Weather unique timestamps | {p1_merge['weather_unique_ts']:,} | {p2_merge['weather_unique_ts']:,} |",
            f"| Aligned (common) timestamps | {p1_merge['common_ts']:,} | {p2_merge['common_ts']:,} |",
            f"| Generation-only timestamps (dropped on inner join) | {p1_merge['gen_only_ts']:,} | {p2_merge['gen_only_ts']:,} |",
            f"| Weather-only timestamps (dropped on inner join) | {p1_merge['weather_only_ts']:,} | {p2_merge['weather_only_ts']:,} |",
            f"| Inverter-level merged rows (inner) | {p1_merge['merged_inv_rows']:,} | {p2_merge['merged_inv_rows']:,} |",
            f"| Inverter-level generation rows dropped | {p1_merge['dropped_gen_rows']:,} | {p2_merge['dropped_gen_rows']:,} |",
            f"| Plant-aggregated unique timestamps | {p1_merge['plant_agg_rows']:,} | {p2_merge['plant_agg_rows']:,} |",
            f"| Plant-aggregated merged rows (inner) | {p1_merge['merged_plant_rows']:,} | {p2_merge['merged_plant_rows']:,} |",
            "",
            "### Inverter-Level vs. Plant-Aggregated Comparison",
            f"- **Plant 1:** Inverter-level mean `AC_POWER` = `{p1_merge['inv_ac_mean']:,.2f}` vs. plant-aggregated mean `AC_POWER` = `{p1_merge['plant_ac_mean']:,.2f}` (max = `{p1_merge['plant_ac_max']:,.2f}` across 22 inverters).",
            f"- **Plant 2:** Inverter-level mean `AC_POWER` = `{p2_merge['inv_ac_mean']:,.2f}` vs. plant-aggregated mean `AC_POWER` = `{p2_merge['plant_ac_mean']:,.2f}` (max = `{p2_merge['plant_ac_max']:,.2f}` across 22 inverters).",
            "- **Note on Plant 2 Inverter Availability:** In Plant 2, not all 22 inverters report at every timestamp (or some report 0/offline), which explains why Plant 2's plant-aggregated mean `AC_POWER` is lower than Plant 1's despite similar per-inverter peak capacity.",
            "",
        ]
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"EDA summary written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
