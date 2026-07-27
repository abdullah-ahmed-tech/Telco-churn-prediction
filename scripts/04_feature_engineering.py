"""
04_feature_engineering.py
Prepares the Telco Churn dataset for predictive modeling:
- Drops customerID
- One-hot encodes categorical features
- Splits into train/test (stratified)
- Applies SMOTE on the training set
Saves processed data to data/processed/.

Usage:
    py scripts/04_feature_engineering.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from imblearn.over_sampling import SMOTE

# ----- Path Setup -----
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ----- Load Cleaned Data -----
print("Loading cleaned data...")
df = pd.read_csv(PROCESSED_DIR / "telco_churn_clean.csv")
print(f"Shape: {df.shape}")

# ----- 1. Separate Features and Target -----
target = 'Churn'
y = df[target]
X = df.drop(columns=[target, 'customerID'], errors='ignore')  # keep customerID out

# Identify categorical and numerical columns
# (After cleaning, categorical columns are stored as 'category' dtype)
cat_cols = X.select_dtypes(include='category').columns.tolist()
num_cols = X.select_dtypes(include=np.number).columns.tolist()
print(f"Categorical columns: {cat_cols}")
print(f"Numerical columns: {num_cols}")

# ----- 2. One-Hot Encode Categorical Features -----
encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
encoded_cats = encoder.fit_transform(X[cat_cols])
encoded_cat_names = encoder.get_feature_names_out(cat_cols)

# Create DataFrame for encoded columns
encoded_df = pd.DataFrame(encoded_cats, columns=encoded_cat_names, index=X.index)

# Combine with numerical columns
X_encoded = pd.concat([X[num_cols], encoded_df], axis=1)
print(f"Encoded feature shape: {X_encoded.shape}")

# ----- 3. Train/Test Split (Stratified) -----
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
print(f"Train churn rate before SMOTE: {y_train.mean()*100:.2f}%")

# ----- 4. Apply SMOTE to Training Data -----
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
print(f"Train set after SMOTE: {X_train_sm.shape}")
print(f"Train churn rate after SMOTE: {y_train_sm.mean()*100:.2f}%")

# ----- 5. Save Processed Data -----
# Save as CSV files for easy loading in modeling script
X_train_sm_df = pd.DataFrame(X_train_sm, columns=X_encoded.columns)
X_test_df = pd.DataFrame(X_test, columns=X_encoded.columns)

X_train_sm_df.to_csv(PROCESSED_DIR / "X_train_sm.csv", index=False)
y_train_sm.to_csv(PROCESSED_DIR / "y_train_sm.csv", index=False, header=True)
X_test_df.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False, header=True)

# Also save the full original encoded dataframe (if needed)
X_encoded.to_csv(PROCESSED_DIR / "X_encoded_full.csv", index=False)
y.to_csv(PROCESSED_DIR / "y_full.csv", index=False, header=True)

# Save feature names for later use
pd.Series(X_encoded.columns).to_csv(PROCESSED_DIR / "feature_names.csv", index=False, header=['feature'])

print("\nFeature engineering completed. All files saved to data/processed/.")