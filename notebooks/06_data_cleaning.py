
from pathlib import Path
import pandas as pd

# ============================================================
# CYBERSENTRY AI
# Phase 2.6 - Data Cleaning & Preparation
# ============================================================

# ------------------------------------------------------------
# 1. Paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

csv_files = list(RAW_DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No dataset found in data/raw")

DATASET_PATH = csv_files[0]

# ------------------------------------------------------------
# 2. Load original dataset
# ------------------------------------------------------------

df = pd.read_csv(DATASET_PATH)

original_count = len(df)

print("=" * 60)
print("CYBERSENTRY AI - DATA CLEANING PIPELINE")
print("=" * 60)

print(f"\nOriginal dataset size: {original_count:,}")

# ------------------------------------------------------------
# 3. Remove missing email text
# ------------------------------------------------------------

before = len(df)

df = df.dropna(subset=["Email Text"]).copy()

missing_removed = before - len(df)

print(f"\nMissing text records removed: {missing_removed:,}")

# ------------------------------------------------------------
# 4. Remove placeholder email text
# ------------------------------------------------------------

df["Email Text"] = df["Email Text"].astype(str)

placeholder_mask = (
    df["Email Text"]
    .str.strip()
    .str.lower()
    .eq("empty")
)

placeholder_removed = placeholder_mask.sum()

df = df.loc[~placeholder_mask].copy()

print(f"Placeholder records removed: {placeholder_removed:,}")

# ------------------------------------------------------------
# 5. Remove known malformed extreme outlier
# ------------------------------------------------------------

outlier_id = 12501

outlier_mask = df["Unnamed: 0"] == outlier_id

outlier_removed = outlier_mask.sum()

df = df.loc[~outlier_mask].copy()

print(f"Malformed outlier records removed: {outlier_removed:,}")

# ------------------------------------------------------------
# 6. Remove exact duplicate email texts
# ------------------------------------------------------------

before = len(df)

df = df.drop_duplicates(
    subset=["Email Text"],
    keep="first"
).copy()

duplicates_removed = before - len(df)

print(f"Duplicate email records removed: {duplicates_removed:,}")

# ------------------------------------------------------------
# 7. Remove identifier column
# ------------------------------------------------------------

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# ------------------------------------------------------------
# 8. Rename columns
# ------------------------------------------------------------

df = df.rename(
    columns={
        "Email Text": "email_text",
        "Email Type": "label"
    }
)

# ------------------------------------------------------------
# 9. Reset dataframe index
# ------------------------------------------------------------

df = df.reset_index(drop=True)

# ------------------------------------------------------------
# 10. Final validation
# ------------------------------------------------------------

print("\n--- CLEANED DATASET VALIDATION ---")

print(f"Final dataset size: {len(df):,}")

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate email texts:")
print(df["email_text"].duplicated().sum())

# ------------------------------------------------------------
# 11. Save cleaned dataset
# ------------------------------------------------------------

cleaned_path = PROCESSED_DATA_DIR / "cleaned_emails.csv"

df.to_csv(cleaned_path, index=False)

# ------------------------------------------------------------
# 12. Create cleaning report
# ------------------------------------------------------------

report = {
    "original_records": original_count,
    "missing_text_removed": missing_removed,
    "placeholder_records_removed": placeholder_removed,
    "malformed_outlier_removed": outlier_removed,
    "duplicate_records_removed": duplicates_removed,
    "final_records": len(df)
}

report_df = pd.DataFrame(
    list(report.items()),
    columns=["Metric", "Value"]
)

report_path = PROCESSED_DATA_DIR / "cleaning_report.csv"

report_df.to_csv(report_path, index=False)

# ------------------------------------------------------------
# 13. Completion
# ------------------------------------------------------------

print("\n--- CLEANING SUMMARY ---")

for metric, value in report.items():
    print(f"{metric}: {value:,}")

print("\nFiles created:")
print(cleaned_path)
print(report_path)

print("\nData cleaning completed successfully!")

print("=" * 60)
