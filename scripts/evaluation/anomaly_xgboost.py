"""
Supervised anomaly detection using XGBoost on log embeddings.
XGBoost classifier trained on labeled embeddings for anomaly detection.
"""

import os
import sys
import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDINGS_DIR, RESULTS_DIR


def evaluate_xgboost(train_embeddings, train_labels, test_embeddings, test_labels):
    """
    Train and evaluate XGBoost classifier on embeddings.
    
    Args:
        train_embeddings: Training embeddings array
        train_labels: Training labels (0=normal, 1=anomaly)
        test_embeddings: Test embeddings array
        test_labels: Test labels (0=normal, 1=anomaly)
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Calculate scale_pos_weight for imbalanced data
    n_normal = np.sum(train_labels == 0)
    n_anomaly = np.sum(train_labels == 1)
    
    if n_anomaly > 0:
        scale_pos_weight = n_normal / n_anomaly
    else:
        scale_pos_weight = 1.0
    
    # Create XGBoost classifier
    clf = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        use_label_encoder=False,
        eval_metric='logloss',
    )
    
    # Train the model
    clf.fit(train_embeddings, train_labels)
    
    # Predict on test set
    preds = clf.predict(test_embeddings)
    
    # Calculate metrics
    f1 = f1_score(test_labels, preds)
    precision = precision_score(test_labels, preds, zero_division=0)
    recall = recall_score(test_labels, preds, zero_division=0)
    
    print(f"  F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")
    print(classification_report(test_labels, preds, target_names=["Normal", "Anomaly"]))
    
    return {"f1": f1, "precision": precision, "recall": recall}


def run_all():
    """
    Run XGBoost evaluation on all datasets and model embeddings.
    """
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
            
            print(f"\n=== {ds} / {model_label} (XGBoost) ===")
            train_data = np.load(train_path)
            test_data = np.load(test_path)
            
            metrics = evaluate_xgboost(
                train_data["embeddings"],
                train_data["labels"],
                test_data["embeddings"],
                test_data["labels"],
            )
            results[ds][model_label] = metrics
    
    # Summary
    print("\n" + "=" * 60)
    print("XGBOOST F1 SCORES (Supervised)")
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
    
    # Save results
    with open(os.path.join(RESULTS_DIR, "xgboost_results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_DIR}/xgboost_results.json")
    
    return results


if __name__ == "__main__":
    run_all()
