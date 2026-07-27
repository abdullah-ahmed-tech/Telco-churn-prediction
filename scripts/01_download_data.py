"""
01_download_data.py
Downloads Telco Customer Churn dataset from Kaggle and performs initial inspection.

Usage:
    py scripts/01_download_data.py
"""

import os
import shutil
import pandas as pd
import kagglehub
from pathlib import Path

# ----- Path Setup -----
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

def download_telco_data():
    """
    Downloads the Telco Customer Churn dataset via kagglehub
    and copies CSV files to data/raw/.
    """
    print("Downloading Telco Customer Churn dataset...")
    # Dataset identifier on Kaggle
    temp_path = kagglehub.dataset_download("blastchar/telco-customer-churn")
    print(f"Downloaded to temporary path: {temp_path}")

    copied_count = 0
    for file in Path(temp_path).glob("*.csv"):
        dest = RAW_DATA_DIR / file.name
        if not dest.exists():
            shutil.copy2(file, dest)
            copied_count += 1
            print(f"   Copied: {file.name}")
        else:
            print(f"   Skipped (already exists): {file.name}")

    if copied_count == 0:
        print("All files already present in data/raw/.")
    else:
        print(f"{copied_count} CSV file(s) copied to data/raw/.")

def quick_inspect():
    """Reads the CSV and prints summary info."""
    print("\n===== Quick Data Inspection =====")
    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if not csv_files:
        print("No CSV files found.")
        return

    for file in csv_files:
        print(f"\n--- {file.name} ---")
        try:
            df = pd.read_csv(file)
            print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
            print("Column names:", list(df.columns))
            print("First 3 rows:")
            print(df.head(3).to_string(index=False))
            # Missing values summary
            missing = df.isnull().sum()
            missing_cols = missing[missing > 0]
            if not missing_cols.empty:
                print("Missing values:")
                for col, cnt in missing_cols.items():
                    print(f"   - {col}: {cnt} ({cnt/len(df)*100:.1f}%)")
            else:
                print("No missing values.")
            # Target column (Churn) distribution
            if 'Churn' in df.columns:
                print("\nChurn distribution:")
                print(df['Churn'].value_counts())
        except Exception as e:
            print(f"Error reading file: {e}")

def main():
    download_telco_data()
    quick_inspect()
    print("\nDone.")

if __name__ == "__main__":
    main()