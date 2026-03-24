"""
Extract log embeddings from SecEncoder or baseline models.
Paper approach: average all token embeddings from the last hidden layer.
For PoC: subsample train/test sets to keep extraction fast.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SECENCODER_DIR, PROCESSED_DIR, EMBEDDINGS_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
MAX_LENGTH = 512
MAX_SAMPLES_TRAIN = 10_000  # Subsample for PoC
MAX_SAMPLES_TEST = 5_000


def load_secencoder(model_dir=None):
    """Load our pretrained SecEncoder (extract encoder from MaskedLM wrapper)."""
    from transformers import DebertaV2ForMaskedLM
    model_dir = model_dir or SECENCODER_DIR
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)
    mlm_model = DebertaV2ForMaskedLM.from_pretrained(model_dir)
    model = mlm_model.deberta  # Extract the encoder backbone
    model.eval().to(DEVICE)
    return model, tokenizer


def load_baseline(model_name):
    """Load a baseline model from HuggingFace."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval().to(DEVICE)
    return model, tokenizer


@torch.no_grad()
def extract_embeddings(texts, model, tokenizer, batch_size=BATCH_SIZE):
    """Extract average token embeddings for a list of texts."""
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Extracting embeddings"):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(DEVICE)

        outputs = model(**inputs)
        hidden_states = outputs.last_hidden_state

        # Average over non-padding tokens
        attention_mask = inputs["attention_mask"].unsqueeze(-1)
        masked_hidden = hidden_states * attention_mask
        mean_embeddings = masked_hidden.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)

        all_embeddings.append(mean_embeddings.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)


def subsample_df(df, max_samples, stratify_col="label"):
    """Stratified subsample keeping anomaly ratio."""
    if len(df) <= max_samples:
        return df
    from sklearn.model_selection import train_test_split
    _, subset = train_test_split(
        df, test_size=max_samples, random_state=42, stratify=df[stratify_col]
    )
    return subset.reset_index(drop=True)


def extract_and_save(dataset_name, model, tokenizer, model_label):
    """Extract embeddings for a dataset and save."""
    processed_dir = os.path.join(PROCESSED_DIR, dataset_name)
    output_dir = os.path.join(EMBEDDINGS_DIR, dataset_name)
    os.makedirs(output_dir, exist_ok=True)

    limits = {"train": MAX_SAMPLES_TRAIN, "test": MAX_SAMPLES_TEST}

    for split in ["train", "test"]:
        parquet_path = os.path.join(processed_dir, f"{split}.parquet")
        if not os.path.exists(parquet_path):
            print(f"  Skipping {split} (not found)")
            continue

        df = pd.read_parquet(parquet_path)
        df = subsample_df(df, limits[split])
        texts = df["text"].tolist()
        labels = df["label"].values

        print(f"  {split}: {len(texts)} samples ({labels.sum()} anomalies)")
        embeddings = extract_embeddings(texts, model, tokenizer)

        np.savez(
            os.path.join(output_dir, f"{model_label}_{split}.npz"),
            embeddings=embeddings,
            labels=labels,
        )
        print(f"  Saved {model_label}_{split}.npz (shape: {embeddings.shape})")


def main():
    datasets = ["hdfs", "bgl", "thunderbird"]

    # 1. SecEncoder
    if os.path.exists(SECENCODER_DIR):
        print("\n=== SecEncoder-Base ===")
        model, tokenizer = load_secencoder()
        for ds in datasets:
            print(f"\nDataset: {ds}")
            extract_and_save(ds, model, tokenizer, "secencoder")
        del model, tokenizer
        torch.cuda.empty_cache()
    else:
        print(f"SecEncoder not found at {SECENCODER_DIR}, skipping")

    # 2. Baselines
    baselines = {
        "bert-large": "bert-large-uncased",
        "deberta-v3-large": "microsoft/deberta-v3-large",
    }

    for label, model_name in baselines.items():
        print(f"\n=== {label} ===")
        try:
            model, tokenizer = load_baseline(model_name)
            for ds in datasets:
                print(f"\nDataset: {ds}")
                extract_and_save(ds, model, tokenizer, label)
            del model, tokenizer
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"Failed to load {model_name}: {e}")


if __name__ == "__main__":
    main()
