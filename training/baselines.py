"""Evaluate two baseline text classifiers on the exact same 3-class test set.

Baselines (compared later with fine-tuned DistilBERT in Phase 2):
1. Keyword rule baseline (rules derived strictly from train.csv n-grams)
2. TF-IDF + Logistic Regression (classical ML baseline)

All metrics are computed on training/data/processed/test.csv (real public data only,
group-split by normalized template to prevent cross-split leakage).
"""

import json
from pathlib import Path
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

BASE_DIR = Path(__file__).parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

LABELS = [
    "neutral",
    "false_urgency",
    "confirm_shaming",
]

# Rules derived strictly from top discriminative phrases in train.csv only
# (never inspected val.csv or test.csv). Checked in priority order.
KEYWORD_RULES = {
    "confirm_shaming": [
        r"\bno thanks\b",
        r"\bno,?\s+i?\s*don'?t\b",
        r"\bfull price\b",
        r"\bdon'?t like\b",
        r"\bdon'?t want\b",
        r"\brather pay\b",
        r"\bi prefer\b",
        r"\bi'?ll rather\b",
        r"\bi'?d rather\b",
        r"\bno thanks,?\s*i'?ll\b",
    ],
    "false_urgency": [
        r"\bonly\b.*\bleft\b",
        r"\bleft in stock\b",
        r"\bitems? left\b",
        r"\bin stock\b",
        r"\bhurry\b",
        r"\blimited time\b",
        r"\bends? in\b",
        r"\breserved for\b",
        r"\bis reserved\b",
        r"\bfor \d+ minutes?\b",
        r"\b\d+ left\b",
        r"\b\d+ days?\b",
    ],
}


def predict_keyword(text: str) -> str:
    lowered = text.lower()
    for label, patterns in KEYWORD_RULES.items():
        for pattern in patterns:
            if re.search(pattern, lowered):
                return label
    return "neutral"


def evaluate_predictions(name: str, y_true: list[str], y_pred: list[str]) -> dict:
    acc = accuracy_score(y_true, y_pred)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS).tolist()
    report_dict = classification_report(
        y_true, y_pred, labels=LABELS, zero_division=0, output_dict=True
    )

    print(f"\n{'=' * 60}")
    print(f"MODEL: {name}")
    print(f"{'=' * 60}")
    print(f"Test size      : {len(y_true)}")
    print(f"Accuracy       : {acc:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall   : {recall:.4f}")
    print(f"Macro F1       : {macro_f1:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0, digits=4))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(f"Labels: {LABELS}")
    for label, row in zip(LABELS, cm):
        print(f"  {label:18s}: {row}")

    return {
        "model": name,
        "test_size": len(y_true),
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(precision), 4),
        "macro_recall": round(float(recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "labels": LABELS,
        "confusion_matrix": cm,
        "per_class": {
            label: {
                "precision": round(float(report_dict[label]["precision"]), 4),
                "recall": round(float(report_dict[label]["recall"]), 4),
                "f1": round(float(report_dict[label]["f1-score"]), 4),
                "support": int(report_dict[label]["support"]),
            }
            for label in LABELS
        },
    }


def evaluate_hard_negatives(name: str, y_pred: list[str]) -> dict:
    """Evaluate all-neutral hard_negatives.csv using accuracy & false positive count only."""
    total = len(y_pred)
    correct = sum(1 for p in y_pred if p == "neutral")
    false_positives = total - correct
    fp_by_label = {}
    for p in y_pred:
        if p != "neutral":
            fp_by_label[p] = fp_by_label.get(p, 0) + 1
    acc = correct / total if total else 0.0

    print(f"\n--- {name} on hard_negatives.csv (n={total}, all neutral) ---")
    print(f"Accuracy       : {acc:.4f} ({correct}/{total})")
    print(f"False Positives: {false_positives}/{total} | By predicted label: {fp_by_label}")

    return {
        "model": name,
        "test_size": total,
        "accuracy": round(float(acc), 4),
        "correct_neutral": correct,
        "false_positives": false_positives,
        "false_positives_by_label": fp_by_label,
    }


def main() -> None:
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    hard_path = PROCESSED_DIR / "hard_negatives.csv"
    hard_df = pd.read_csv(hard_path) if hard_path.exists() else None

    X_train = train_df["text"].fillna("").tolist()
    y_train = train_df["label"].tolist()
    X_test = test_df["text"].fillna("").tolist()
    y_test = test_df["label"].tolist()
    X_hard = hard_df["text"].fillna("").tolist() if hard_df is not None else []

    # 1. Keyword rule baseline (train-derived rules)
    kw_preds = [predict_keyword(t) for t in X_test]
    kw_metrics = evaluate_predictions("Keyword Baseline (train-derived)", y_test, kw_preds)
    kw_hard = evaluate_hard_negatives("Keyword Baseline (train-derived)", [predict_keyword(t) for t in X_hard]) if X_hard else None

    # 2. TF-IDF + Logistic Regression baseline
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_train_vec, y_train)
    lr_preds = clf.predict(X_test_vec).tolist()
    lr_metrics = evaluate_predictions("TF-IDF + Logistic Regression", y_test, lr_preds)
    lr_hard = (
        evaluate_hard_negatives("TF-IDF + Logistic Regression", clf.predict(vectorizer.transform(X_hard)).tolist())
        if X_hard
        else None
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "baseline_metrics.json"
    payload = {"keyword_baseline": kw_metrics, "tfidf_logreg": lr_metrics}
    if kw_hard is not None and lr_hard is not None:
        payload["hard_negatives"] = {
            "keyword_baseline": kw_hard,
            "tfidf_logreg": lr_hard,
        }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics to {out_path}")


if __name__ == "__main__":
    main()
