"""
02_cleaning.py
Loads the raw Telco Customer Churn CSV, performs cleaning operations,
and saves the processed dataset to data/processed/.

Usage:
    py scripts/02_cleaning.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ----- Path Setup -----
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ----- Load Raw Data -----
raw_files = list(RAW_DIR.glob("*.csv"))
if not raw_files:
    raise FileNotFoundError("No CSV files found in data/raw/. Run 01_download_data.py first.")

raw_file = raw_files[0]  # Assume single file
print(f"Loading data from: {raw_file.name}")
df = pd.read_csv(raw_file)

# ----- Initial Info -----
print(f"Original shape: {df.shape}")
print(f"Column names:\n{df.columns.tolist()}")

# ----- 1. Handle TotalCharges -----
# The column may contain blanks (spaces) that should be treated as missing.
if 'TotalCharges' in df.columns:
    # Convert to numeric, coercing errors (blanks become NaN)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    missing_before = df['TotalCharges'].isnull().sum()
    if missing_before > 0:
        print(f"Found {missing_before} missing values in TotalCharges.")
        # For customers with tenure 0, TotalCharges should be 0 (not missing).
        zero_tenure_mask = df['tenure'] == 0
        if zero_tenure_mask.any():
            df.loc[zero_tenure_mask, 'TotalCharges'] = 0.0
            print(f"Filled {zero_tenure_mask.sum()} zero-tenure customers with 0.0.")
        # Check remaining missing
        remaining = df['TotalCharges'].isnull().sum()
        if remaining > 0:
            # Very few; drop these rows
            print(f"Dropping {remaining} rows with still missing TotalCharges.")
            df.dropna(subset=['TotalCharges'], inplace=True)

# ----- 2. Convert Data Types -----
# SeniorCitizen is actually categorical (0/1 -> No/Yes)
if 'SeniorCitizen' in df.columns:
    df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})

# Convert all object columns to category for efficiency, except customerID
categorical_cols = df.select_dtypes(include='object').columns
for col in categorical_cols:
    if col != 'customerID':   # keep as string
        df[col] = df[col].astype('category')

# ----- 3. Encode Target Variable (Churn) -----
if 'Churn' in df.columns:
    # Map Yes -> 1, No -> 0
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    print("Target 'Churn' encoded: 1=Yes, 0=No.")

# ----- 4. Drop unnecessary columns (if any) -----
# customerID is not a predictor, keep it for identification
# No other columns to drop based on dataset.

# ----- Final Check -----
print(f"Cleaned shape: {df.shape}")
print("Missing values after cleaning:")
print(df.isnull().sum())

# ----- Save Cleaned Data -----
output_path = PROCESSED_DIR / "telco_churn_clean.csv"
df.to_csv(output_path, index=False)
print(f"Saved cleaned dataset to: {output_path}")