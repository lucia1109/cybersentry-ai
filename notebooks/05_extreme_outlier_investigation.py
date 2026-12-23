from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

csv_files = list(RAW_DATA_DIR.glob("*.csv"))
df = pd.read_csv(csv_files[0])

# Investigate record ID 12501
record = df[df["Unnamed: 0"] == 12501].iloc[0]

email = str(record["Email Text"])

print("=" * 60)
print("EXTREME OUTLIER INVESTIGATION")
print("=" * 60)

print(f"Record ID: {record['Unnamed: 0']}")
print(f"Classification: {record['Email Type']}")
print(f"Character length: {len(email):,}")

print("\n--- FIRST 500 CHARACTERS ---")
print(email[:500])

print("\n--- LAST 500 CHARACTERS ---")
print(email[-500:])

print("\n--- NEWLINE COUNT ---")
print(email.count("\n"))

print("\n--- UNIQUE CHARACTER COUNT ---")
print(len(set(email)))

print("\n--- FIRST 100 CHARACTERS OF EACH 1-MILLION-CHARACTER CHUNK ---")

for start in range(0, len(email), 1_000_000):
    chunk = email[start:start + 1_000_000]

    print(f"\nChunk starting at character {start:,}")
    print(chunk[:100].replace("\n", " "))

print("\nInvestigation complete.")