from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "nlp_processed_emails.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "final_ml_dataset.csv"

REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "final_dataset_report.csv"

# --------------------------------------------------
# 1. Load the NLP processed dataset
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

original_size = len(df)

print("=" * 60)
print("CYBERSENTRY AI - FINAL DATASET PREPARATION")
print("=" * 60)

print("Starting records:", original_size)

# --------------------------------------------------
# 2. Remove blank processed emails
# --------------------------------------------------

df["processed_text"] = df["processed_text"].fillna("")

blank_mask = df["processed_text"].str.strip() == ""

blank_removed = blank_mask.sum()

df = df[~blank_mask].copy()

print("\nBlank records removed:", blank_removed)

# --------------------------------------------------
# 3. Remove duplicate processed emails
# Keep the first occurrence of each email
# --------------------------------------------------

duplicate_count = df.duplicated(
    subset=["processed_text"],
    keep="first"
).sum()

df = df.drop_duplicates(
    subset=["processed_text"],
    keep="first"
).copy()

print("Duplicate records removed:", duplicate_count)

# --------------------------------------------------
# 4. Reset index
# --------------------------------------------------

df = df.reset_index(drop=True)

# --------------------------------------------------
# 5. Final validation
# --------------------------------------------------

print("\n--- FINAL DATASET VALIDATION ---")

print("Final records:", len(df))

print("Missing labels:", df["label"].isna().sum())

print(
    "Missing processed texts:",
    df["processed_text"].isna().sum()
)

print(
    "Blank processed texts:",
    (df["processed_text"].str.strip() == "").sum()
)

print(
    "Duplicate processed texts:",
    df["processed_text"].duplicated().sum()
)

print("\n--- CLASS DISTRIBUTION ---")

class_distribution = df["label"].value_counts()

print(class_distribution)

print("\n--- CLASS PERCENTAGES ---")

print(
    df["label"].value_counts(normalize=True).mul(100).round(2)
)

# --------------------------------------------------
# 6. Save final dataset
# --------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# 7. Generate final dataset report
# --------------------------------------------------

report = pd.DataFrame({
    "metric": [
        "original_records",
        "blank_records_removed",
        "duplicate_records_removed",
        "final_records",
        "safe_email_records",
        "phishing_email_records"
    ],
    "value": [
        original_size,
        blank_removed,
        duplicate_count,
        len(df),
        (df["label"] == "Safe Email").sum(),
        (df["label"] == "Phishing Email").sum()
    ]
})

report.to_csv(REPORT_PATH, index=False)

print("\nFiles created:")
print(OUTPUT_PATH)
print(REPORT_PATH)

print("\nFinal dataset preparation completed successfully!")