"""
Supervised LSTM anomaly detection on log embeddings.
Paper's primary evaluation method: feed embedding sequences into LSTM -> binary classification.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDINGS_DIR, RESULTS_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AnomalyLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout, bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (batch, embedding_dim) -> treat as single-step sequence
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, embedding_dim)
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]  # last timestep
        return self.classifier(out).squeeze(-1)


def train_and_evaluate(train_embeddings, train_labels, test_embeddings, test_labels,
                       epochs=20, lr=1e-3, batch_size=256):
    input_dim = train_embeddings.shape[1]
    model = AnomalyLSTM(input_dim).to(DEVICE)

    # Handle class imbalance
    pos_weight = torch.tensor(
        [(train_labels == 0).sum() / max((train_labels == 1).sum(), 1)]
    ).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_dataset = TensorDataset(
        torch.FloatTensor(train_embeddings),
        torch.FloatTensor(train_labels),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Train
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")

    # Evaluate
    model.eval()
    with torch.no_grad():
        test_x = torch.FloatTensor(test_embeddings).to(DEVICE)
        logits = model(test_x)
        preds = (torch.sigmoid(logits) > 0.5).cpu().numpy().astype(int)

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

            print(f"\n=== {ds} / {model_label} (Supervised LSTM) ===")
            train_data = np.load(train_path)
            test_data = np.load(test_path)

            metrics = train_and_evaluate(
                train_data["embeddings"], train_data["labels"],
                test_data["embeddings"], test_data["labels"],
            )
            results[ds][model_label] = metrics

    # Summary table
    print("\n" + "=" * 60)
    print("SUPERVISED LSTM F1 SCORES")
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
    with open(os.path.join(RESULTS_DIR, "lstm_results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_DIR}/lstm_results.json")

    return results


if __name__ == "__main__":
    run_all()
