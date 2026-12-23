
import re
from pathlib import Path

import joblib
import spacy


# Project root: CyberSentry-AI/
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "models" / "comparison" / "linear_svm.joblib"

# Load model once when the API starts
model = joblib.load(MODEL_PATH)

# Load the same spaCy tokenizer used during preprocessing
nlp = spacy.load(
    "en_core_web_sm",
    disable=["tagger", "parser", "attribute_ruler", "lemmatizer", "ner"],
)


def normalize_email_text(text: str) -> str:
    text = str(text)

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URL ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.\w+\b",
        " EMAIL ",
        text,
    )

    text = re.sub(r"\s+", " ", text)
    text = text.lower()

    return text.strip()


def preprocess_email(text: str) -> str:
    normalized_text = normalize_email_text(text)

    doc = nlp(normalized_text)

    tokens = [
        token.text
        for token in doc
        if not token.is_space
    ]

    return " ".join(tokens)


def predict_email(email_text: str) -> dict:
    processed_text = preprocess_email(email_text)

    prediction = model.predict([processed_text])[0]
    decision_score = float(model.decision_function([processed_text])[0])

    return {
        "prediction": prediction,
        "decision_score": decision_score,
        "model": "LinearSVC",
    }
