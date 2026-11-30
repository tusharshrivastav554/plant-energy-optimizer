"""
convert_te_rdata.py
-------------------
Converts TEP_FaultFree_Training.RData and TEP_FaultFree_Testing.RData
to CSV files the notebooks can read directly.

Usage:
    python src/data/convert_te_rdata.py

Place the .RData files in data/raw/te/ first.
"""
import pyreadr
import pandas as pd
from pathlib import Path

TE_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "te"

files = {
    "TEP_FaultFree_Training.RData": "fault_free_training.csv",
    "TEP_FaultFree_Testing.RData":  "fault_free_testing.csv",
}

for rdata_name, csv_name in files.items():
    rdata_path = TE_DIR / rdata_name
    csv_path   = TE_DIR / csv_name

    if csv_path.exists():
        print(f"Already converted: {csv_name}  (delete it to re-convert)")
        continue

    if not rdata_path.exists():
        print(f"NOT FOUND: {rdata_path}")
        print(f"  → Download from Harvard Dataverse and place in {TE_DIR}")
        continue

    print(f"Reading {rdata_name}  ({rdata_path.stat().st_size / 1e6:.1f} MB)...")
    result = pyreadr.read_r(str(rdata_path))

    # The .RData usually contains one data frame; grab the first key
    key = list(result.keys())[0]
    df  = result[key]
    print(f"  Shape: {df.shape}   Columns: {list(df.columns[:6])} ...")

    df.to_csv(csv_path, index=False)
    print(f"  Saved → {csv_path}")

print("\nDone. You can now run notebook 02.")
