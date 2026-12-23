from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "nlp_processed_emails.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("CYBERSENTRY AI - DUPLICATE INVESTIGATION")
print("=" * 60)

# --------------------------------------------------
# 1. Investigate zero-token / blank records
# --------------------------------------------------

blank_records = df[
    df["processed_text"].fillna("").str.strip() == ""
]

print("\n--- BLANK PROCESSED TEXTS ---")
print("Count:", len(blank_records))

# --------------------------------------------------
# 2. Find duplicate processed texts
# --------------------------------------------------

duplicates = df[df.duplicated(
    subset="processed_text",
    keep=False
)].copy()

print("\n--- DUPLICATE RECORDS ---")
print("Records involved in duplicates:", len(duplicates))

# --------------------------------------------------
# 3. Check whether duplicate texts have conflicting labels
# --------------------------------------------------

duplicate_groups = duplicates.groupby("processed_text")

conflicting_groups = duplicate_groups.filter(
    lambda group: group["label"].nunique() > 1
)

print("\n--- LABEL CONFLICTS ---")
print("Conflicting duplicate records:", len(conflicting_groups))

print(
    "Conflicting duplicate groups:",
    conflicting_groups["processed_text"].nunique()
)

# --------------------------------------------------
# 4. Display examples of duplicate groups
# --------------------------------------------------

print("\n--- DUPLICATE EXAMPLES ---")

shown = 0

for text, group in duplicate_groups:

    if shown >= 10:
        break

    print("\n" + "-" * 50)
    print("Occurrences:", len(group))
    print("Labels:", group["label"].tolist())
    print("Text preview:")
    print(text[:500])

    shown += 1

# --------------------------------------------------
# 5. Display conflicting duplicate examples
# --------------------------------------------------

print("\n--- CONFLICTING LABEL EXAMPLES ---")

shown = 0

for text, group in conflicting_groups.groupby("processed_text"):

    if shown >= 10:
        break

    print("\n" + "-" * 50)
    print("Labels:", group["label"].tolist())
    print("Text preview:")
    print(text.iloc[0][:500])

    shown += 1

print("\nDuplicate investigation complete.")