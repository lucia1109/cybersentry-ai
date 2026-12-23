
# ============================================================
# CyberSentry AI
# Phase 2.2: Dataset Inspection
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. Locate the project and dataset
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

csv_files = list(RAW_DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV dataset found in: {RAW_DATA_DIR}"
    )

DATASET_PATH = csv_files[0]

print("=" * 60)
print("CYBERSENTRY AI - DATASET INSPECTION")
print("=" * 60)

print(f"\nDataset selected: {DATASET_PATH.name}")

# ------------------------------------------------------------
# 2. Load the dataset
# ------------------------------------------------------------

df = pd.read_csv(DATASET_PATH)

print("\nDataset successfully loaded.")

# ------------------------------------------------------------
# 3. Inspect dataset dimensions
# ------------------------------------------------------------

print("\n--- DATASET DIMENSIONS ---")

rows, columns = df.shape

print(f"Number of rows: {rows}")
print(f"Number of columns: {columns}")

# ------------------------------------------------------------
# 4. Inspect column names
# ------------------------------------------------------------

print("\n--- COLUMN NAMES ---")

print(df.columns.tolist())

# ------------------------------------------------------------
# 5. Preview the data
# ------------------------------------------------------------

print("\n--- FIRST 5 ROWS ---")

print(df.head())

# ------------------------------------------------------------
# 6. Inspect data types and memory usage
# ------------------------------------------------------------

print("\n--- DATA INFORMATION ---")

df.info()

# ------------------------------------------------------------
# 7. Check missing values
# ------------------------------------------------------------

print("\n--- MISSING VALUES ---")

missing_values = df.isnull().sum()

print(missing_values)

print("\nTotal missing values:", df.isnull().sum().sum())

# ------------------------------------------------------------
# 8. Check duplicate records
# ------------------------------------------------------------

print("\n--- DUPLICATE RECORDS ---")

duplicate_count = df.duplicated().sum()

print(f"Duplicate rows: {duplicate_count}")

# ------------------------------------------------------------
# 9. Inspect categorical values
# ------------------------------------------------------------

print("\n--- UNIQUE VALUES PER COLUMN ---")

for column in df.columns:
    if df[column].dtype == "object":
        print(f"\nColumn: {column}")
        print(f"Unique values: {df[column].nunique()}")
        
        if df[column].nunique() < 20:
            print(df[column].value_counts())

# ------------------------------------------------------------
# 10. Basic statistical summary
# ------------------------------------------------------------

print("\n--- STATISTICAL SUMMARY ---")

print(df.describe(include="all"))

# ------------------------------------------------------------
# 11. Email text length analysis
# ------------------------------------------------------------

text_columns = [
    column for column in df.columns
    if df[column].dtype == "object"
]

if text_columns:
    candidate_text_column = text_columns[0]

    text_lengths = df[candidate_text_column].astype(str).str.len()

    print("\n--- TEXT LENGTH ANALYSIS ---")

    print(f"Column analysed: {candidate_text_column}")
    print(f"Average text length: {text_lengths.mean():.2f}")
    print(f"Maximum text length: {text_lengths.max()}")
    print(f"Minimum text length: {text_lengths.min()}")

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETE")
print("=" * 60)
