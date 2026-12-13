"""
Stream-inspect data_Q1_2024.zip without extracting 10 GB of CSVs to disk.
Logs total rows, unique drives, drive models, failure counts, and SMART column coverage.
"""
import zipfile
from collections import Counter
from pathlib import Path
import pandas as pd

RAW_ZIP = Path("/home/shivam/Desktop/7th sem/UG-1 Dissertation/data/raw/data_Q1_2024.zip")


def main():
    if not RAW_ZIP.exists():
        raise FileNotFoundError(f"Missing {RAW_ZIP}")

    total_rows = 0
    model_counts = Counter()
    model_failures = Counter()
    failed_serials = set()
    all_serials = set()
    sample_cols = None
    non_null_counts = None
    sampled_rows = 0

    with zipfile.ZipFile(RAW_ZIP, "r") as zf:
        csv_names = sorted(
            n for n in zf.namelist()
            if n.endswith(".csv") and not n.startswith("__MACOSX")
        )
        print(f"Found {len(csv_names)} daily CSV files in {RAW_ZIP.name}")

        for idx, name in enumerate(csv_names):
            with zf.open(name) as f:
                df = pd.read_csv(f, low_memory=False)
            if sample_cols is None:
                sample_cols = list(df.columns)
                non_null_counts = pd.Series(0, index=sample_cols, dtype="int64")

            total_rows += len(df)
            all_serials.update(df["serial_number"].dropna().unique())
            model_counts.update(df["model"].dropna().value_counts().to_dict())

            fails = df[df["failure"] == 1]
            if len(fails) > 0:
                failed_serials.update(fails["serial_number"].dropna().unique())
                model_failures.update(fails["model"].dropna().value_counts().to_dict())

            # Sample every 10th day for fast non-null coverage estimate
            if idx % 10 == 0:
                sampled_rows += len(df)
                non_null_counts += df[sample_cols].notna().sum()

            if (idx + 1) % 30 == 0 or (idx + 1) == len(csv_names):
                print(f"  Processed {idx + 1}/{len(csv_names)} files | rows={total_rows:,} | failed_serials={len(failed_serials)}")

    print("\n=== FLEET SUMMARY ===")
    print(f"Total drive-day rows : {total_rows:,}")
    print(f"Unique serial_numbers: {len(all_serials):,}")
    print(f"Unique failed drives : {len(failed_serials):,}")

    print("\n=== TOP 12 MODELS BY FAILURE COUNT ===")
    for model, fcnt in model_failures.most_common(12):
        print(f"  {model:25s} | failures={fcnt:4d} | drive-days={model_counts[model]:,}")

    print("\n=== SMART RAW COLUMNS WITH >= 90% COVERAGE (SAMPLED) ===")
    cov = (non_null_counts / max(sampled_rows, 1)) * 100.0
    for col in sample_cols:
        if col.endswith("_raw") and cov[col] >= 90.0:
            print(f"  {col:18s}: {cov[col]:6.2f}%")


if __name__ == "__main__":
    main()
