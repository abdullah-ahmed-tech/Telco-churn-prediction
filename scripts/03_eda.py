"""
03_eda.py
Exploratory Data Analysis on the cleaned Telco Churn dataset.
Generates visualizations highlighting churn patterns and saves them
in reports/figures/.

Usage:
    py scripts/03_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# ----- Style & Paths -----
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['figure.figsize'] = (12, 6)

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ----- Load Cleaned Data -----
print("Loading cleaned data...")
df = pd.read_csv(PROCESSED_DIR / "telco_churn_clean.csv")

# Convert categoricals back for plotting (they were saved as categories)
# We'll also convert SeniorCitizen back to Yes/No if needed (but already done)
# No need to change; plotly handles categories fine, matplotlib needs object
# We'll use seaborn/matplotlib; categories are fine.

# Basic info
print(f"Shape: {df.shape}")
print(f"Churn rate: {df['Churn'].mean()*100:.2f}%")

# ================== 1. Overall Churn Distribution ==================
def plot_churn_distribution(df):
    churn_counts = df['Churn'].value_counts()
    labels = ['No', 'Yes']
    colors = ['#2ecc71', '#e74c3c']
    fig, ax = plt.subplots()
    ax.pie(churn_counts, labels=labels, autopct='%1.1f%%', startangle=90,
           colors=colors, explode=(0, 0.05))
    ax.set_title('Overall Churn Rate')
    path = REPORTS_DIR / '01_churn_distribution.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_churn_distribution(df)

# ================== 2. Churn by Demographics ==================
def plot_demographic_churn(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    demo_cols = ['SeniorCitizen', 'Partner', 'Dependents']
    for i, col in enumerate(demo_cols):
        ax = axes[i]
        # Group by col and Churn
        crosstab = pd.crosstab(df[col], df['Churn'], normalize='index') * 100
        crosstab.columns = ['No', 'Yes']
        crosstab.plot(kind='bar', stacked=True, color=['#2ecc71','#e74c3c'], ax=ax)
        ax.set_title(f'Churn by {col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Percentage')
        ax.legend(loc='upper right')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    path = REPORTS_DIR / '02_churn_demographics.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_demographic_churn(df)

# ================== 3. Churn by Services ==================
def plot_service_churn(df):
    service_cols = ['InternetService', 'Contract', 'PaymentMethod']
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, col in enumerate(service_cols):
        ax = axes[i]
        crosstab = pd.crosstab(df[col], df['Churn'], normalize='index') * 100
        crosstab.columns = ['No', 'Yes']
        crosstab.plot(kind='barh', stacked=True, color=['#2ecc71','#e74c3c'], ax=ax)
        ax.set_title(f'Churn by {col}')
        ax.set_xlabel('Percentage')
        ax.set_ylabel(col)
        ax.legend(loc='lower right')
    fig.tight_layout()
    path = REPORTS_DIR / '03_churn_services.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_service_churn(df)

# ================== 4. Tenure & MonthlyCharges vs Churn ==================
def plot_numerical_churn(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Tenure vs Churn
    sns.boxplot(x='Churn', y='tenure', data=df, palette=['#2ecc71','#e74c3c'], ax=axes[0])
    axes[0].set_title('Tenure by Churn')
    axes[0].set_xlabel('Churn')
    axes[0].set_ylabel('Tenure (months)')
    axes[0].set_xticklabels(['No','Yes'])
    # MonthlyCharges vs Churn
    sns.boxplot(x='Churn', y='MonthlyCharges', data=df, palette=['#2ecc71','#e74c3c'], ax=axes[1])
    axes[1].set_title('Monthly Charges by Churn')
    axes[1].set_xlabel('Churn')
    axes[1].set_ylabel('Monthly Charges ($)')
    axes[1].set_xticklabels(['No','Yes'])
    fig.tight_layout()
    path = REPORTS_DIR / '04_tenure_monthly_charges.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_numerical_churn(df)

# ================== 5. Correlation Heatmap (Numeric) ==================
def plot_correlation(df):
    # Select only numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=.5, ax=ax, fmt='.2f')
    ax.set_title('Correlation Matrix (Numeric Features)')
    path = REPORTS_DIR / '05_correlation_heatmap.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_correlation(df)

print("\nEDA completed. All figures saved to reports/figures/.")