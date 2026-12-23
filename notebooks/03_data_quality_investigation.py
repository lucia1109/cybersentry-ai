from pathlib import Path
import pandas as pd

# Locate project and dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

csv_files = list(RAW_DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No dataset found")

df = pd.read_csv(csv_files[0])

# Calculate email lengths
df["email_length"] = df["Email Text"].fillna("").astype(str).str.len()

print("=" * 60)
print("CYBERSENTRY AI - DATA QUALITY INVESTIGATION")
print("=" * 60)

# ------------------------------------------------
# 1. Investigate unusually long emails
# ------------------------------------------------

print("\n--- TOP 10 LONGEST EMAILS ---")

longest_emails = df.nlargest(10, "email_length")

for _, row in longest_emails.iterrows():

    print("\n-----------------------------------")

    print(f"Record ID: {row['Unnamed: 0']}")
    print(f"Email Type: {row['Email Type']}")
    print(f"Length: {row['email_length']:,} characters")

    # Print only the first 300 characters
    email_preview = str(row["Email Text"])[:300]

    print(f"Preview: {email_preview}")

# ------------------------------------------------
# 2. Count placeholder records by class
# ------------------------------------------------

print("\n--- PLACEHOLDER DISTRIBUTION ---")

placeholder_mask = (
    df["Email Text"]
    .astype("string")
    .str.strip()
    .str.lower()
    .eq("empty")
)

placeholder_distribution = df.loc[placeholder_mask, "Email Type"].value_counts()

print(placeholder_distribution)

# ------------------------------------------------
# 3. Investigate repeated email text
# ------------------------------------------------

print("\n--- DUPLICATE EMAIL TEXT ANALYSIS ---")

valid_emails = df.dropna(subset=["Email Text"])

duplicate_mask = valid_emails.duplicated(
    subset=["Email Text"],
    keep=False
)

duplicate_emails = valid_emails[duplicate_mask]

print(f"Rows involved in repeated email text: {len(duplicate_emails)}")

print("\nDuplicate email groups by class:")
print(duplicate_emails["Email Type"].value_counts())

# ------------------------------------------------
# 4. Check whether identical emails have conflicting labels
# ------------------------------------------------

label_counts_per_email = (
    valid_emails.groupby("Email Text")["Email Type"].nunique()
)

conflicting_labels = label_counts_per_email[
    label_counts_per_email > 1
]

print(
    "\nIdentical email texts with conflicting labels:",
    len(conflicting_labels)
)

print("\nInvestigation complete.")
