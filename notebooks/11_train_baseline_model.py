
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ==================================================
# 1. PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "final_ml_dataset.csv"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "phishing_detection_baseline.joblib"
METRICS_PATH = REPORT_DIR / "baseline_metrics.json"
REPORT_PATH = REPORT_DIR / "baseline_classification_report.txt"

# ==================================================
# 2. LOAD DATA
# ==================================================

print("=" * 65)
print("CYBERSENTRY AI - BASELINE MODEL TRAINING")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

X = df["processed_text"]
y = df["label"]

print("\nDataset loaded:", len(df), "records")

print("\nClass distribution:")
print(y.value_counts())

# ==================================================
# 3. TRAIN / TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n--- DATA SPLIT ---")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==================================================
# 4. BUILD ML PIPELINE
# ==================================================

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=100000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])

# ==================================================
# 5. TRAIN MODEL
# ==================================================

print("\nTraining Logistic Regression model...")
pipeline.fit(X_train, y_train)

print("Training completed successfully!")

# ==================================================
# 6. PREDICTIONS
# ==================================================

y_pred = pipeline.predict(X_test)

# Probability of the phishing class
phishing_label = "Phishing Email"

phishing_index = list(pipeline.classes_).index(phishing_label)

y_proba = pipeline.predict_proba(X_test)[:, phishing_index]

# ==================================================
# 7. EVALUATION
# ==================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=phishing_label
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label=phishing_label
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=phishing_label
)

roc_auc = roc_auc_score(
    (y_test == phishing_label).astype(int),
    y_proba
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Safe Email", "Phishing Email"]
)

print("\n" + "=" * 65)
print("MODEL PERFORMANCE")
print("=" * 65)

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC-AUC:  {roc_auc:.4f}")

# ==================================================
# 8. CONFUSION MATRIX
# ==================================================

print("\n--- CONFUSION MATRIX ---")
print("Labels: [Safe Email, Phishing Email]")
print(cm)

# ==================================================
# 9. CLASSIFICATION REPORT
# ==================================================

report = classification_report(
    y_test,
    y_pred,
    labels=["Safe Email", "Phishing Email"],
    digits=4
)

print("\n--- CLASSIFICATION REPORT ---")
print(report)

# ==================================================
# 10. SAVE METRICS
# ==================================================

metrics = {
    "model": "TF-IDF + Logistic Regression",
    "dataset_size": len(df),
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "accuracy": float(accuracy),
    "phishing_precision": float(precision),
    "phishing_recall": float(recall),
    "phishing_f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "confusion_matrix": cm.tolist(),
    "confusion_matrix_labels": [
        "Safe Email",
        "Phishing Email"
    ]
}

with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=4)

with open(REPORT_PATH, "w") as f:
    f.write(report)

# ==================================================
# 11. SAVE MODEL
# ==================================================

joblib.dump(pipeline, MODEL_PATH)

print("\n--- SAVED ARTIFACTS ---")
print("Model:", MODEL_PATH)
print("Metrics:", METRICS_PATH)
print("Classification report:", REPORT_PATH)

print("\nBaseline model training completed successfully!")
