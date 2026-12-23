
from pathlib import Path
import re
import pandas as pd
import spacy

# ============================================================
# CYBERSENTRY AI
# Phase 2.7 - First NLP Preprocessing Pipeline
# ============================================================

# ------------------------------------------------------------
# 1. Project paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "cleaned_emails.csv"
OUTPUT_FILE = PROCESSED_DIR / "nlp_processed_emails.csv"

# ------------------------------------------------------------
# 2. Load cleaned data
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("CYBERSENTRY AI - NLP PREPROCESSING")
print("=" * 60)

print(f"Dataset loaded: {len(df):,} emails")

# ------------------------------------------------------------
# 3. Load spaCy
# ------------------------------------------------------------

nlp = spacy.load("en_core_web_sm")

# We only need tokenisation for this first pipeline.
# Disable other components for faster processing.
nlp.disable_pipes(
    "tagger",
    "parser",
    "attribute_ruler",
    "lemmatizer",
    "ner"
)

# ------------------------------------------------------------
# 4. Define text normalisation
# ------------------------------------------------------------

def normalize_email_text(text):

    text = str(text)

    # Replace URLs with a consistent token
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URL ",
        text,
        flags=re.IGNORECASE
    )

    # Replace email addresses with a consistent token
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.\w+\b",
        " EMAIL ",
        text
    )

    # Standardise whitespace
    text = re.sub(r"\s+", " ", text)

    # Convert to lowercase
    text = text.lower()

    return text.strip()

# ------------------------------------------------------------
# 5. Tokenisation
# ------------------------------------------------------------

def tokenize_text(text):

    doc = nlp(text)

    tokens = [
        token.text
        for token in doc
        if not token.is_space
    ]

    return tokens

# ------------------------------------------------------------
# 6. Process emails
# ------------------------------------------------------------

print("\nProcessing email text...")

df["normalized_text"] = df["email_text"].apply(
    normalize_email_text
)

df["tokens"] = df["normalized_text"].apply(
    tokenize_text
)

df["token_count"] = df["tokens"].apply(len)

df["processed_text"] = df["tokens"].apply(
    lambda tokens: " ".join(tokens)
)

# ------------------------------------------------------------
# 7. Display examples
# ------------------------------------------------------------

print("\n--- NLP PIPELINE EXAMPLES ---")

for i in range(min(3, len(df))):

    print("\n-----------------------------------")

    print("CLASS:", df.iloc[i]["label"])

    print("\nORIGINAL TEXT:")
    print(df.iloc[i]["email_text"][:300])

    print("\nNORMALIZED TEXT:")
    print(df.iloc[i]["normalized_text"][:300])

    print("\nTOKENS:")
    print(df.iloc[i]["tokens"][:30])

    print("\nTOKEN COUNT:")
    print(df.iloc[i]["token_count"])

# ------------------------------------------------------------
# 8. Token statistics
# ------------------------------------------------------------

print("\n--- TOKEN STATISTICS ---")

print(df["token_count"].describe())

print("\nAverage tokens by class:")

print(
    df.groupby("label")["token_count"]
    .mean()
    .round(2)
)

# ------------------------------------------------------------
# 9. Save processed dataset
# ------------------------------------------------------------

# Convert token lists into strings for CSV storage
df["tokens"] = df["tokens"].apply(
    lambda tokens: " ".join(tokens)
)

df.to_csv(OUTPUT_FILE, index=False)

print("\n--- OUTPUT ---")

print(f"Processed dataset saved to: {OUTPUT_FILE}")

print("\nNLP preprocessing completed successfully!")

print("=" * 60)
