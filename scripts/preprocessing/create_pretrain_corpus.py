"""
Combine all preprocessed log corpora into a single pretrain corpus
for BPE tokenizer training and MLM pretraining.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    HDFS_PROCESSED_DIR, BGL_PROCESSED_DIR,
    THUNDERBIRD_PROCESSED_DIR, PRETRAIN_CORPUS, PROCESSED_DIR,
)

CORPUS_FILES = [
    os.path.join(HDFS_PROCESSED_DIR, "pretrain_corpus.txt"),
    os.path.join(BGL_PROCESSED_DIR, "pretrain_corpus.txt"),
    os.path.join(THUNDERBIRD_PROCESSED_DIR, "pretrain_corpus.txt"),
]


def combine(shuffle=True):
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    all_lines = []
    for corpus_file in CORPUS_FILES:
        if not os.path.exists(corpus_file):
            print(f"WARNING: {corpus_file} not found, skipping")
            continue
        with open(corpus_file, 'r') as f:
            lines = f.readlines()
        print(f"Loaded {len(lines):,} lines from {corpus_file}")
        all_lines.extend(lines)

    print(f"\nTotal lines: {len(all_lines):,}")

    if shuffle:
        random.seed(42)
        random.shuffle(all_lines)
        print("Shuffled.")

    with open(PRETRAIN_CORPUS, 'w') as f:
        f.writelines(all_lines)

    size_mb = os.path.getsize(PRETRAIN_CORPUS) / (1024 * 1024)
    print(f"Saved combined corpus to {PRETRAIN_CORPUS} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    combine()
