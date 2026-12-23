
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ==================================================
# 1. PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "final_ml_dataset.csv"

OUTPUT_DIR = ROOT / "models" / "tuning"
REPORT_DIR = ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

LABEL = "Phishing Email"
LABELS = ["Safe Email", "Phishing Email"]

# ==================================================
# 2. LOAD DATA
# ==================================================

print("=" * 65)
print("CYBERSENTRY AI - LINEAR SVM THRESHOLD TUNING")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

X = df["processed_text"]
y = df["label"]

# First hold out the final test set.
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split the development data into training and validation.
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev,
    test_size=0.20,
    random_state=42,
    stratify=y_dev
)

print("\nTraining:", len(X_train))
print("Validation:", len(X_val))
print("Final test:", len(X_test))

# ==================================================
# 3. BUILD AND TRAIN MODEL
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
        LinearSVC(
            random_state=42,
            max_iter=3000
        )
    )
])

print("\nTraining Linear SVM...")
pipeline.fit(X_train, y_train)

# ==================================================
# 4. GET VALIDATION SCORES
# ==================================================

val_scores = pipeline.decision_function(X_val)

# LinearSVC decision scores are oriented towards classes_[1].
phishing_index = list(pipeline.classes_).index(LABEL)

if phishing_index == 0:
    val_scores = -val_scores

# ==================================================
# 5. THRESHOLD SEARCH
# ==================================================

thresholds = np.arange(-1.0, 1.01, 0.05)

results = []

for threshold in thresholds:

    val_pred = np.where(
        val_scores >= threshold,
        LABEL,
        "Safe Email"
    )

    precision = precision_score(
        y_val, val_pred,
        pos_label=LABEL,
        zero_division=0
    )

    recall = recall_score(
        y_val, val_pred,
        pos_label=LABEL,
        zero_division=0
    )

    f1 = f1_score(
        y_val, val_pred,
        pos_label=LABEL,
        zero_division=0
    )

    results.append({
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    })

threshold_df = pd.DataFrame(results)

# Select the threshold with the highest F1.
best_row = threshold_df.loc[
    threshold_df["f1_score"].idxmax()
]

best_threshold = float(best_row["threshold"])

print("\n--- BEST VALIDATION THRESHOLD ---")
print(best_row.to_string())

# Save threshold search results.
threshold_df.to_csv(
    REPORT_DIR / "svm_threshold_results.csv",
    index=False
)

# ==================================================
# 6. FINAL TEST EVALUATION
# ==================================================

test_scores = pipeline.decision_function(X_test)

if phishing_index == 0:
    test_scores = -test_scores

test_pred = np.where(
    test_scores >= best_threshold,
    LABEL,
    "Safe Email"
)

accuracy = accuracy_score(y_test, test_pred)

precision = precision_score(
    y_test, test_pred,
    pos_label=LABEL
)

recall = recall_score(
    y_test, test_pred,
    pos_label=LABEL
)

f1 = f1_score(
    y_test, test_pred,
    pos_label=LABEL
)

roc_auc = roc_auc_score(
    (y_test == LABEL).astype(int),
    test_scores
)

cm = confusion_matrix(
    y_test,
    test_pred,
    labels=LABELS
)

report = classification_report(
    y_test,
    test_pred,
    labels=LABELS,
    digits=4
)

print("\n" + "=" * 65)
print("TUNED LINEAR SVM - FINAL TEST RESULTS")
print("=" * 65)

print(f"\nThreshold: {best_threshold:.2f}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

# ==================================================
# 7. SAVE ARTIFACTS
# ==================================================

model_path = OUTPUT_DIR / "tuned_linear_svm.joblib"

joblib.dump({
    "pipeline": pipeline,
    "threshold": best_threshold,
    "phishing_label": LABEL
}, model_path)

metrics = {
    "model": "TF-IDF + Tuned Linear SVM",
    "threshold": best_threshold,
    "accuracy": float(accuracy),
    "phishing_precision": float(precision),
    "phishing_recall": float(recall),
    "phishing_f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "confusion_matrix": cm.tolist(),
    "validation_samples": len(X_val),
    "final_test_samples": len(X_test)
}

with open(
    REPORT_DIR / "tuned_svm_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

with open(
    REPORT_DIR / "tuned_svm_classification_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

print("\nSaved model:", model_path)
print("Saved metrics:", REPORT_DIR / "tuned_svm_metrics.json")
print("\nThreshold tuning completed!")
