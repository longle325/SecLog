"""
Prepare BGL dataset for anomaly detection.
BGL is line-level: each log line has its own label.
Format: Label Timestamp Date Node Datetime NodeRepeat Type Component Level Content
Label: '-' = normal, anything else = anomaly alert type.
Paper split: 189.9K train, 47.4K test.
"""

import pandas as pd
import os
import sys
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BGL_RAW_LOG, BGL_PROCESSED_DIR


def parse_bgl_line(line):
    """Parse a single BGL log line."""
    parts = line.strip().split(None, 9)
    if len(parts) < 10:
        return None
    label_str = parts[0]
    content = parts[9]
    label = 0 if label_str == '-' else 1
    return {
        'label': label,
        'text': content,
        'component': parts[7],
        'level': parts[8],
    }


def prepare(max_lines=None):
    os.makedirs(BGL_PROCESSED_DIR, exist_ok=True)

    print(f"Reading BGL logs from {BGL_RAW_LOG}...")
    samples = []
    line_count = 0
    errors = 0

    with open(BGL_RAW_LOG, 'r') as f:
        for line in f:
            line_count += 1
            parsed = parse_bgl_line(line)
            if parsed:
                samples.append(parsed)
            else:
                errors += 1
            if max_lines and line_count >= max_lines:
                break
            if line_count % 1_000_000 == 0:
                print(f"  Processed {line_count:,} lines...")

    df = pd.DataFrame(samples)
    print(f"Total lines: {line_count:,}, parsed: {len(df):,}, errors: {errors}")
    print(f"Normal: {(df['label']==0).sum():,}, Anomaly: {(df['label']==1).sum():,} ({df['label'].mean()*100:.1f}%)")

    # Train/test split (80/20, stratified)
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['label']
    )
    print(f"Train: {len(train_df):,} ({train_df['label'].sum():,} anomalies)")
    print(f"Test: {len(test_df):,} ({test_df['label'].sum():,} anomalies)")

    train_df.to_parquet(os.path.join(BGL_PROCESSED_DIR, "train.parquet"), index=False)
    test_df.to_parquet(os.path.join(BGL_PROCESSED_DIR, "test.parquet"), index=False)

    # Save raw text for pretrain corpus
    with open(os.path.join(BGL_PROCESSED_DIR, "pretrain_corpus.txt"), 'w') as f:
        for text in df['text']:
            f.write(text + '\n')

    print(f"\nSaved to {BGL_PROCESSED_DIR}")
    return train_df, test_df


if __name__ == "__main__":
    prepare()
