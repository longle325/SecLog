"""
Extract embeddings from pretrained DeBERTa-v2-xlarge (NL pretrained baseline).
This is the key comparison: same architecture family as SecEncoder, but pretrained on NL text instead of security logs.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROCESSED_DIR, EMBEDDINGS_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "microsoft/deberta-v2-xlarge"
MODEL_LABEL = "deberta-v2-xlarge"
BATCH_SIZE = 4  # 900M params model, keep small for 12GB VRAM
MAX_LENGTH = 512
MAX_SAMPLES_TRAIN = 10_000
MAX_SAMPLES_TEST = 5_000


@torch.no_grad()
def extract_embeddings(texts, model, tokenizer, batch_size=BATCH_SIZE):
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Extracting embeddings"):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(
            batch_texts, padding=True, truncation=True,
            max_length=MAX_LENGTH, return_tensors="pt",
        ).to(DEVICE)
        outputs = model(**inputs)
        hidden_states = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1)
        masked_hidden = hidden_states * attention_mask
        mean_embeddings = masked_hidden.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)
        all_embeddings.append(mean_embeddings.cpu().numpy())
    return np.concatenate(all_embeddings, axis=0)


def subsample_df(df, max_samples):
    if len(df) <= max_samples:
        return df
    from sklearn.model_selection import train_test_split
    _, subset = train_test_split(df, test_size=max_samples, random_state=42, stratify=df["label"])
    return subset.reset_index(drop=True)


def main():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval().to(DEVICE)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {param_count/1e6:.0f}M params, device={DEVICE}")

    datasets = ["hdfs", "bgl", "thunderbird"]
    limits = {"train": MAX_SAMPLES_TRAIN, "test": MAX_SAMPLES_TEST}

    for ds in datasets:
        print(f"\nDataset: {ds}")
        output_dir = os.path.join(EMBEDDINGS_DIR, ds)
        os.makedirs(output_dir, exist_ok=True)

        for split in ["train", "test"]:
            out_path = os.path.join(output_dir, f"{MODEL_LABEL}_{split}.npz")
            if os.path.exists(out_path):
                print(f"  {split}: already exists, skipping")
                continue

            parquet_path = os.path.join(PROCESSED_DIR, ds, f"{split}.parquet")
            if not os.path.exists(parquet_path):
                print(f"  {split}: data not found, skipping")
                continue

            df = pd.read_parquet(parquet_path)
            df = subsample_df(df, limits[split])
            texts = df["text"].tolist()
            labels = df["label"].values

            print(f"  {split}: {len(texts)} samples ({labels.sum()} anomalies)")
            embeddings = extract_embeddings(texts, model, tokenizer)

            np.savez(out_path, embeddings=embeddings, labels=labels)
            print(f"  Saved {MODEL_LABEL}_{split}.npz (shape: {embeddings.shape})")


if __name__ == "__main__":
    main()
