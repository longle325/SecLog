"""
Prepare Thunderbird dataset for anomaly detection.
Thunderbird is line-level like BGL.
Format: Label Timestamp Date User Month Day Time Location Component PID Content
Label: '-' = normal, anything else = anomaly.
Paper split: 399.9K train, 99.9K test.
We subsample to 500K lines (file is 30GB/~200M lines) for PoC.
"""

import pandas as pd
import os
import sys
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import THUNDERBIRD_RAW_LOG, THUNDERBIRD_PROCESSED_DIR

MAX_SAMPLES = 500_000  # Target sample count for PoC
SAMPLE_INTERVAL = 400  # ~200M lines / 500K = every 400th line


def parse_thunderbird_line(line):
    """Parse a single Thunderbird log line."""
    parts = line.strip().split(None, 9)
    if len(parts) < 10:
        return None
    label_str = parts[0]
    content = parts[9]
    label = 0 if label_str == '-' else 1
    return {
        'label': label,
        'text': content,
    }


def prepare(max_samples=MAX_SAMPLES):
    os.makedirs(THUNDERBIRD_PROCESSED_DIR, exist_ok=True)

    print(f"Reading Thunderbird logs from {THUNDERBIRD_RAW_LOG}...")
    print(f"Sampling every {SAMPLE_INTERVAL}th line, target ~{max_samples:,} samples")

    # Two-pass: first collect all anomalies + uniformly sampled normals
    samples = []
    line_count = 0
    errors = 0
    anomaly_count = 0

    with open(THUNDERBIRD_RAW_LOG, 'r', errors='replace') as f:
        for line in f:
            line_count += 1
            parsed = parse_thunderbird_line(line)
            if parsed is None:
                errors += 1
            elif parsed['label'] == 1:
                # Keep ALL anomalies
                samples.append(parsed)
                anomaly_count += 1
            elif line_count % SAMPLE_INTERVAL == 0:
                # Uniformly sample normal lines
                samples.append(parsed)
            if len(samples) >= max_samples and anomaly_count > 0:
                break
            if line_count % 5_000_000 == 0:
                print(f"  Scanned {line_count:,} lines, collected {len(samples):,} samples ({anomaly_count:,} anomalies)...")

    df = pd.DataFrame(samples)
    print(f"Total lines: {line_count:,}, parsed: {len(df):,}, errors: {errors}")
    print(f"Normal: {(df['label']==0).sum():,}, Anomaly: {(df['label']==1).sum():,} ({df['label'].mean()*100:.1f}%)")

    # Train/test split (80/20, stratified)
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['label']
    )
    print(f"Train: {len(train_df):,} ({train_df['label'].sum():,} anomalies)")
    print(f"Test: {len(test_df):,} ({test_df['label'].sum():,} anomalies)")

    train_df.to_parquet(os.path.join(THUNDERBIRD_PROCESSED_DIR, "train.parquet"), index=False)
    test_df.to_parquet(os.path.join(THUNDERBIRD_PROCESSED_DIR, "test.parquet"), index=False)

    # Save raw text for pretrain corpus
    with open(os.path.join(THUNDERBIRD_PROCESSED_DIR, "pretrain_corpus.txt"), 'w') as f:
        for text in df['text']:
            f.write(text + '\n')

    print(f"\nSaved to {THUNDERBIRD_PROCESSED_DIR}")
    return train_df, test_df


if __name__ == "__main__":
    prepare()
