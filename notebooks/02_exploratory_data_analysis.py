
# ============================================================
# CyberSentry AI
# Phase 2.3: Exploratory Data Analysis (EDA)
# ============================================================

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------
# 1. Project paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "exploratory"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_files = list(RAW_DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV dataset found in data/raw")

DATASET_PATH = csv_files[0]

# ------------------------------------------------------------
# 2. Load dataset
# ------------------------------------------------------------

df = pd.read_csv(DATASET_PATH)

print("=" * 60)
print("CYBERSENTRY AI - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# ------------------------------------------------------------
# 3. Class distribution
# ------------------------------------------------------------

print("\n--- CLASS DISTRIBUTION ---")

class_counts = df["Email Type"].value_counts()

print(class_counts)

class_percentages = (
    df["Email Type"].value_counts(normalize=True) * 100
)

print("\nClass percentages:")
print(class_percentages.round(2))

# Visualise class distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Email Type",
    hue="Email Type",
    legend=False
)

plt.title("Distribution of Email Classes")
plt.xlabel("Email Classification")
plt.ylabel("Number of Emails")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_distribution.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 4. Missing and placeholder text
# ------------------------------------------------------------

print("\n--- EMAIL TEXT QUALITY ---")

missing_text = df["Email Text"].isna().sum()

placeholder_text = (
    df["Email Text"]
    .astype("string")
    .str.strip()
    .str.lower()
    .eq("empty")
    .sum()
)

print(f"Missing email texts: {missing_text}")
print(f'Literal "empty" placeholders: {placeholder_text}')

# ------------------------------------------------------------
# 5. Email length analysis
# ------------------------------------------------------------

print("\n--- EMAIL LENGTH ANALYSIS ---")

df["email_length"] = (
    df["Email Text"]
    .fillna("")
    .astype(str)
    .str.len()
)

print(df["email_length"].describe())

# Visualise email lengths
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="email_length",
    hue="Email Type",
    bins=50,
    element="step"
)

plt.title("Distribution of Email Lengths")
plt.xlabel("Number of Characters")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "email_length_distribution.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 6. Compare email lengths between classes
# ------------------------------------------------------------

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="Email Type",
    y="email_length",
    hue="Email Type",
    legend=False
)

plt.title("Email Length by Classification")
plt.xlabel("Email Classification")
plt.ylabel("Email Length (Characters)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "email_length_by_class.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 7. Investigate repeated email text
# ------------------------------------------------------------

print("\n--- REPEATED EMAIL TEXT ---")

valid_text = df["Email Text"].dropna()

text_duplicate_count = valid_text.duplicated().sum()

print(f"Repeated email text records: {text_duplicate_count}")

# ------------------------------------------------------------
# 8. Email length by class
# ------------------------------------------------------------

print("\n--- AVERAGE EMAIL LENGTH BY CLASS ---")

average_lengths = df.groupby("Email Type")["email_length"].mean()

print(average_lengths.round(2))

# ------------------------------------------------------------
# 9. Save summary results
# ------------------------------------------------------------

summary = pd.DataFrame({
    "Class": class_counts.index,
    "Count": class_counts.values,
    "Percentage": class_percentages.values
})

summary.to_csv(
    OUTPUT_DIR / "class_distribution_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 10. Completion message
# ------------------------------------------------------------

print("\n--- EDA OUTPUTS ---")

print(f"Charts and reports saved to: {OUTPUT_DIR}")

print("\nEDA completed successfully!")

print("=" * 60)
