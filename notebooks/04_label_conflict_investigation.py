from pathlib import Path
import pandas as pd

# Locate dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

csv_files = list(RAW_DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("Dataset not found")

df = pd.read_csv(csv_files[0])

# Remove rows with missing email text for this investigation
valid_emails = df.dropna(subset=["Email Text"])

# Find emails associated with more than one label
label_counts = (
    valid_emails.groupby("Email Text")["Email Type"]
    .nunique()
)

conflicting_texts = label_counts[label_counts > 1].index

print("=" * 60)
print("LABEL CONFLICT INVESTIGATION")
print("=" * 60)

print(f"Conflicting email texts found: {len(conflicting_texts)}")

# Display conflicting examples
for email_text in conflicting_texts:

    records = valid_emails[
        valid_emails["Email Text"] == email_text
    ]

    print("\n" + "-" * 60)

    print("EMAIL LENGTH:", len(str(email_text)))

    print("ASSIGNED LABELS:")
    print(records["Email Type"].value_counts())

    print("\nRECORD IDs:")
    print(records["Unnamed: 0"].tolist())

    print("\nEMAIL PREVIEW:")
    print(str(email_text)[:500])

print("\nInvestigation complete.")