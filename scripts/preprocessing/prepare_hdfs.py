"""
Prepare HDFS dataset for anomaly detection.
HDFS is session-based: logs are grouped by block ID, labels are per-session.
Paper split: 20K train, 5K test.
"""

import pandas as pd
import os
import re
import sys
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import HDFS_PREPROCESSED_DIR, HDFS_RAW_LOG, HDFS_PROCESSED_DIR


def extract_block_id(line):
    match = re.search(r'(blk_-?\d+)', line)
    return match.group(1) if match else None


def extract_content(line):
    """Extract the log content part (after the structured fields)."""
    parts = line.strip().split()
    if len(parts) >= 6:
        for i, p in enumerate(parts):
            if p.endswith(':') and i >= 4:
                return ' '.join(parts[i:])
        return ' '.join(parts[5:])
    return line.strip()


def prepare():
    os.makedirs(HDFS_PROCESSED_DIR, exist_ok=True)

    # Load anomaly labels
    labels_df = pd.read_csv(os.path.join(HDFS_PREPROCESSED_DIR, "anomaly_label.csv"))
    label_map = dict(zip(labels_df['BlockId'], labels_df['Label']))
    print(f"Total blocks with labels: {len(label_map)}")
    print(f"Normal: {sum(1 for v in label_map.values() if v == 'Normal')}")
    print(f"Anomaly: {sum(1 for v in label_map.values() if v == 'Anomaly')}")

    # Group raw log lines by block ID
    print(f"\nReading raw logs from {HDFS_RAW_LOG}...")
    block_logs = {}
    line_count = 0
    with open(HDFS_RAW_LOG, 'r') as f:
        for line in f:
            line_count += 1
            block_id = extract_block_id(line)
            if block_id:
                if block_id not in block_logs:
                    block_logs[block_id] = []
                block_logs[block_id].append(extract_content(line))
            if line_count % 1_000_000 == 0:
                print(f"  Processed {line_count:,} lines...")

    print(f"Total lines: {line_count:,}")
    print(f"Unique blocks found: {len(block_logs)}")

    # Build dataset: each sample = (session_text, label)
    samples = []
    for block_id, logs in block_logs.items():
        if block_id in label_map:
            label = 1 if label_map[block_id] == 'Anomaly' else 0
            session_text = ' [SEP] '.join(logs)
            samples.append({
                'block_id': block_id,
                'text': session_text,
                'label': label,
                'num_logs': len(logs)
            })

    df = pd.DataFrame(samples)
    print(f"\nDataset: {len(df)} sessions, {df['label'].sum()} anomalies ({df['label'].mean()*100:.1f}%)")

    # Train/test split (80/20, stratified)
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['label']
    )
    print(f"Train: {len(train_df)} ({train_df['label'].sum()} anomalies)")
    print(f"Test: {len(test_df)} ({test_df['label'].sum()} anomalies)")

    train_df.to_parquet(os.path.join(HDFS_PROCESSED_DIR, "train.parquet"), index=False)
    test_df.to_parquet(os.path.join(HDFS_PROCESSED_DIR, "test.parquet"), index=False)

    # Save raw text for pretrain corpus
    with open(os.path.join(HDFS_PROCESSED_DIR, "pretrain_corpus.txt"), 'w') as f:
        for logs in block_logs.values():
            for log_line in logs:
                f.write(log_line + '\n')

    print(f"\nSaved to {HDFS_PROCESSED_DIR}")
    return train_df, test_df


if __name__ == "__main__":
    prepare()
