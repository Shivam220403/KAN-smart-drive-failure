"""
Leak-free Backblaze Q1 2024 SMART telemetry pipeline.
  - Pass 1: Identify all failed drives (T_fail) + stratified sample of healthy drives (10:1).
  - Pass 2: Extract 14 universal SMART raw sensors (>=96.8% coverage) + 7-day rolling deltas.
  - Labeling: 14-day pre-failure window (target=1), 15-30d ambiguous buffer excluded.
  - Splitting: Strict drive-level (serial_number) 70/15/15 stratified split with assertions.
"""
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_ZIP = Path("/home/shivam/Desktop/7th sem/UG-1 Dissertation/data/raw/data_Q1_2024.zip")
OUT_DIR = Path("/home/shivam/Desktop/7th sem/UG-1 Dissertation/data/processed")

SMART_RAW_COLS = [
    "smart_1_raw",    # Read Error Rate
    "smart_3_raw",    # Spin-Up Time
    "smart_4_raw",    # Start/Stop Count
    "smart_5_raw",    # Reallocated Sectors Count
    "smart_7_raw",    # Seek Error Rate
    "smart_9_raw",    # Power-On Hours
    "smart_10_raw",   # Spin Retry Count
    "smart_12_raw",   # Power Cycle Count
    "smart_192_raw",  # Power-Off Retract Count
    "smart_193_raw",  # Load Cycle Count
    "smart_194_raw",  # Temperature (Celsius)
    "smart_197_raw",  # Current Pending Sector Count
    "smart_198_raw",  # Offline Uncorrectable Sector Count
    "smart_199_raw",  # UDMA CRC Error Count
]

DELTA_COLS = ["smart_1_raw", "smart_5_raw", "smart_7_raw", "smart_197_raw", "smart_198_raw"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    with zipfile.ZipFile(RAW_ZIP, "r") as zf:
        csv_names = sorted(
            n for n in zf.namelist()
            if n.endswith(".csv") and not n.startswith("__MACOSX")
        )

        # Pass 1: Identify failed drives and all healthy drives
        print("Pass 1: Scanning for failed & healthy serial numbers...")
        fail_dates = {}
        all_serials = set()
        for name in csv_names:
            with zf.open(name) as f:
                df = pd.read_csv(f, usecols=["date", "serial_number", "failure"])
            all_serials.update(df["serial_number"].dropna().unique())
            fails = df[df["failure"] == 1]
            for _, row in fails.iterrows():
                s = row["serial_number"]
                d = pd.to_datetime(row["date"])
                if s not in fail_dates or d > fail_dates[s]:
                    fail_dates[s] = d

        failed_serials = set(fail_dates.keys())
        healthy_serials = sorted(all_serials - failed_serials)
        n_healthy_sample = min(len(healthy_serials), 10 * len(failed_serials))
        sampled_healthy = set(rng.choice(healthy_serials, size=n_healthy_sample, replace=False))
        keep_serials = failed_serials | sampled_healthy
        print(f"  Failed drives: {len(failed_serials)} | Sampled healthy: {len(sampled_healthy)} | Total cohort: {len(keep_serials)}")

        # Pass 2: Extract SMART telemetry for cohort
        print("Pass 2: Extracting SMART telemetry for cohort...")
        usecols = ["date", "serial_number", "model", "failure"] + SMART_RAW_COLS
        chunks = []
        for idx, name in enumerate(csv_names):
            with zf.open(name) as f:
                df = pd.read_csv(f, usecols=lambda c: c in usecols, low_memory=False)
            df = df[df["serial_number"].isin(keep_serials)]
            chunks.append(df)
            if (idx + 1) % 30 == 0 or (idx + 1) == len(csv_names):
                print(f"  Extracted {idx + 1}/{len(csv_names)} files")

    full_df = pd.concat(chunks, ignore_index=True)
    full_df["date"] = pd.to_datetime(full_df["date"])
    full_df = full_df.sort_values(["serial_number", "date"]).reset_index(drop=True)

    # Feature engineering: 7-day rolling deltas & temperature rolling mean
    print("Engineering 7-day rolling deltas...")
    grp = full_df.groupby("serial_number", sort=False)
    for col in DELTA_COLS:
        full_df[f"{col}_delta7"] = grp[col].diff(7).fillna(0.0)
    full_df["smart_194_raw_mean7"] = grp["smart_194_raw"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )

    # 14-day pre-failure window labeling + 15-30d buffer exclusion
    print("Applying 14-day pre-failure window...")
    full_df["t_fail"] = full_df["serial_number"].map(fail_dates)
    days_to_fail = (full_df["t_fail"] - full_df["date"]).dt.days
    full_df["days_to_fail"] = days_to_fail

    is_failed_drive = full_df["t_fail"].notna()
    in_pos_window = is_failed_drive & (days_to_fail >= 0) & (days_to_fail <= 14)
    in_buffer = is_failed_drive & (days_to_fail > 14) & (days_to_fail <= 30)

    full_df["target"] = in_pos_window.astype(np.int64)
    # Keep healthy drives, positive window, or >30d before failure; drop 15-30d ambiguous buffer
    full_df = full_df[~in_buffer].reset_index(drop=True)

    # Strict drive-level stratified split (70% Train / 15% Val / 15% Test)
    drive_labels = full_df.groupby("serial_number")["target"].max()
    serials = drive_labels.index.to_numpy()
    y_drive = drive_labels.to_numpy()

    s_train, s_tmp, y_train_d, y_tmp_d = train_test_split(
        serials, y_drive, test_size=0.30, stratify=y_drive, random_state=42
    )
    s_val, s_test, _, _ = train_test_split(
        s_tmp, y_tmp_d, test_size=0.50, stratify=y_tmp_d, random_state=42
    )

    set_tr, set_va, set_te = set(s_train), set(s_val), set(s_test)
    assert len(set_tr & set_va) == 0, "Leakage between Train and Val!"
    assert len(set_tr & set_te) == 0, "Leakage between Train and Test!"
    assert len(set_va & set_te) == 0, "Leakage between Val and Test!"

    train_df = full_df[full_df["serial_number"].isin(set_tr)].reset_index(drop=True)
    val_df = full_df[full_df["serial_number"].isin(set_va)].reset_index(drop=True)
    test_df = full_df[full_df["serial_number"].isin(set_te)].reset_index(drop=True)

    train_df.to_parquet(OUT_DIR / "train.parquet", index=False)
    val_df.to_parquet(OUT_DIR / "val.parquet", index=False)
    test_df.to_parquet(OUT_DIR / "test.parquet", index=False)

    feature_cols = SMART_RAW_COLS + [f"{c}_delta7" for c in DELTA_COLS] + ["smart_194_raw_mean7"]
    summary = {
        "feature_cols": feature_cols,
        "splits": {
            "train": {"rows": len(train_df), "pos_rows": int(train_df["target"].sum()), "drives": len(set_tr), "failed_drives": int(train_df.groupby("serial_number")["target"].max().sum())},
            "val":   {"rows": len(val_df),   "pos_rows": int(val_df["target"].sum()),   "drives": len(set_va), "failed_drives": int(val_df.groupby("serial_number")["target"].max().sum())},
            "test":  {"rows": len(test_df),  "pos_rows": int(test_df["target"].sum()),  "drives": len(set_te), "failed_drives": int(test_df.groupby("serial_number")["target"].max().sum())},
        },
    }
    with open(OUT_DIR / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PROCESSED DATASET SUMMARY ===")
    for k, v in summary["splits"].items():
        pos_pct = 100.0 * v["pos_rows"] / v["rows"]
        print(f"  {k:5s}: rows={v['rows']:7,d} | pos_rows={v['pos_rows']:5,d} ({pos_pct:.2f}%) | drives={v['drives']:5,d} | failed_drives={v['failed_drives']}")


if __name__ == "__main__":
    main()
