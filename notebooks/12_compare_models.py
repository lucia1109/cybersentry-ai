
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# ==================================================
# 1. PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "final_ml_dataset.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "comparison"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

PHISHING_LABEL = "Phishing Email"
CLASS_LABELS = ["Safe Email", "Phishing Email"]

# ==================================================
# 2. LOAD DATA
# ==================================================

print("=" * 65)
print("CYBERSENTRY AI - MODEL COMPARISON")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

X = df["processed_text"]
y = df["label"]

print("\nDataset:", len(df), "records")
print("\nClass distribution:")
print(y.value_counts())

# ==================================================
# 3. SAME TRAIN / TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==================================================
# 4. DEFINE MODELS
# ==================================================

def create_pipeline(classifier):
    return Pipeline([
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
        ("classifier", classifier)
    ])


models = {
    "Logistic Regression": create_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    ),

    "Multinomial Naive Bayes": create_pipeline(
        MultinomialNB()
    ),

    "Linear SVM": create_pipeline(
        LinearSVC(
            random_state=42,
            max_iter=3000
        )
    )
}

# ==================================================
# 5. TRAIN AND EVALUATE
# ==================================================

results = []
classification_reports = {}

for model_name, pipeline in models.items():

    print("\n" + "=" * 65)
    print("TRAINING:", model_name)
    print("=" * 65)

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    # Obtain scores for the phishing class.
    classifier = pipeline.named_steps["classifier"]

    if hasattr(pipeline, "predict_proba"):
        phishing_index = list(pipeline.classes_).index(
            PHISHING_LABEL
        )
        y_scores = pipeline.predict_proba(X_test)[:, phishing_index]

    else:
        # LinearSVC uses decision scores, not probabilities.
        y_scores = pipeline.decision_function(X_test)

        if pipeline.classes_[1] != PHISHING_LABEL:
            y_scores = -y_scores

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        pos_label=PHISHING_LABEL
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label=PHISHING_LABEL
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label=PHISHING_LABEL
    )

    roc_auc = roc_auc_score(
        (y_test == PHISHING_LABEL).astype(int),
        y_scores
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=CLASS_LABELS
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        digits=4
    )

    classification_reports[model_name] = report

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "phishing_precision": precision,
        "phishing_recall": recall,
        "phishing_f1_score": f1,
        "roc_auc": roc_auc,
        "false_positives": int(cm[0][1]),
        "false_negatives": int(cm[1][0])
    })

    # Save trained model
    safe_name = model_name.lower().replace(" ", "_")

    model_path = MODEL_DIR / f"{safe_name}.joblib"
    joblib.dump(pipeline, model_path)

    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

# ==================================================
# 6. SAVE COMPARISON RESULTS
# ==================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="phishing_f1_score",
    ascending=False
)

comparison_path = REPORT_DIR / "model_comparison.csv"

comparison.to_csv(comparison_path, index=False)

reports_path = REPORT_DIR / "model_classification_reports.txt"

with open(reports_path, "w", encoding="utf-8") as f:
    for model_name, report in classification_reports.items():
        f.write("=" * 65 + "\n")
        f.write(model_name + "\n")
        f.write("=" * 65 + "\n")
        f.write(report + "\n\n")

# ==================================================
# 7. DISPLAY FINAL COMPARISON
# ==================================================

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(comparison.to_string(index=False))

print("\n--- SAVED ARTIFACTS ---")
print("Comparison:", comparison_path)
print("Classification reports:", reports_path)
print("Trained models:", MODEL_DIR)

print("\nModel comparison completed successfully!")
