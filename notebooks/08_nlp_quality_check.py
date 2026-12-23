from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "nlp_processed_emails.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("CYBERSENTRY AI - NLP QUALITY CHECK")
print("=" * 60)

# 1. Check zero-token emails
zero_token_emails = df[df["token_count"] == 0]

print("\n--- ZERO TOKEN RECORDS ---")
print("Count:", len(zero_token_emails))

if len(zero_token_emails) > 0:
    for _, row in zero_token_emails.head(10).iterrows():
        print("\nLabel:", row["label"])
        print("Original text:", repr(row["email_text"][:200]))

# 2. Check unusually long processed emails
print("\n--- LONGEST PROCESSED EMAILS ---")

longest = df.nlargest(5, "token_count")

for _, row in longest.iterrows():
    print("\nLabel:", row["label"])
    print("Token count:", row["token_count"])
    print("Preview:", row["email_text"][:200])

# 3. Confirm dataset integrity
print("\n--- DATASET INTEGRITY ---")

print("Total records:", len(df))
print("Missing labels:", df["label"].isna().sum())
print("Missing processed text:", df["processed_text"].isna().sum())
print("Duplicate processed text:", df["processed_text"].duplicated().sum())

# 4. Confirm class distribution
print("\n--- CLASS DISTRIBUTION ---")
print(df["label"].value_counts())

print("\nQuality check complete.")
