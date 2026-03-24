"""
Unsupervised anomaly detection using Isolation Forest on log embeddings.
Paper also uses this as an unsupervised baseline.
"""

import os
import sys
import json
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDINGS_DIR, RESULTS_DIR


def evaluate_isolation_forest(train_embeddings, test_embeddings, test_labels, contamination=0.2):
    clf = IsolationForest(
        n_estimators=400,              # More trees for stability
        max_samples=0.8,               # Use 80% of training data per tree (was 256 default)
        max_features=1.0,              # Use all embedding dimensions
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(train_embeddings)

    # -1 = anomaly, 1 = normal in sklearn
    raw_preds = clf.predict(test_embeddings)
    preds = (raw_preds == -1).astype(int)

    f1 = f1_score(test_labels, preds)
    precision = precision_score(test_labels, preds, zero_division=0)
    recall = recall_score(test_labels, preds, zero_division=0)

    print(f"  F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")
    print(classification_report(test_labels, preds, target_names=["Normal", "Anomaly"]))

    return {"f1": f1, "precision": precision, "recall": recall}


def run_all():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    datasets = ["hdfs", "bgl", "thunderbird"]
    model_labels = ["secencoder", "bert-large", "deberta-v3-large", "deberta-v2-xlarge"]

    results = {}
    for ds in datasets:
        results[ds] = {}
        for model_label in model_labels:
            train_path = os.path.join(EMBEDDINGS_DIR, ds, f"{model_label}_train.npz")
            test_path = os.path.join(EMBEDDINGS_DIR, ds, f"{model_label}_test.npz")

            if not os.path.exists(train_path) or not os.path.exists(test_path):
                print(f"Skipping {ds}/{model_label} (embeddings not found)")
                continue

            print(f"\n=== {ds} / {model_label} (Isolation Forest) ===")
            train_data = np.load(train_path)
            test_data = np.load(test_path)

            # Estimate contamination from train labels if available
            anomaly_ratio = train_data["labels"].mean()
            contamination = max(0.01, min(anomaly_ratio, 0.5)) if anomaly_ratio > 0 else 0.1

            metrics = evaluate_isolation_forest(
                train_data["embeddings"],
                test_data["embeddings"],
                test_data["labels"],
                contamination=contamination,
            )
            results[ds][model_label] = metrics

    # Summary
    print("\n" + "=" * 60)
    print("ISOLATION FOREST F1 SCORES (Unsupervised)")
    print("=" * 60)
    print(f"{'Dataset':<15} {'SecEncoder':<15} {'BERT-large':<15} {'DeBERTa-v3':<15} {'DeBERTa-v2-xl':<15}")
    print("-" * 60)
    for ds in datasets:
        row = f"{ds:<15}"
        for ml in model_labels:
            if ml in results.get(ds, {}):
                row += f" {results[ds][ml]['f1']:.4f}        "
            else:
                row += f" {'N/A':<14}"
        print(row)

    with open(os.path.join(RESULTS_DIR, "isolation_forest_results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_DIR}/isolation_forest_results.json")

    return results


if __name__ == "__main__":
    run_all()
