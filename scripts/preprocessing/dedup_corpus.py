"""
Deduplicate and optionally subset pretrain corpus.
Paper uses MinHash dedup (reduced data 73%). We use exact dedup for simplicity.
"""

import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PRETRAIN_CORPUS

SUBSET_SIZE = 200_000  # For PoC. Set to None to keep all unique lines.


def dedup(subset_size=SUBSET_SIZE):
    print(f"Reading {PRETRAIN_CORPUS}...")
    seen = set()
    unique_lines = []
    total = 0
    dupes = 0

    with open(PRETRAIN_CORPUS, 'r') as f:
        for line in f:
            total += 1
            if line not in seen:
                seen.add(line)
                unique_lines.append(line)
            else:
                dupes += 1
            if total % 2_000_000 == 0:
                print(f"  Scanned {total:,} lines, {dupes:,} duplicates found...")

    print(f"\nTotal: {total:,}, Unique: {len(unique_lines):,}, Duplicates removed: {dupes:,} ({dupes/total*100:.1f}%)")

    if subset_size and len(unique_lines) > subset_size:
        random.seed(42)
        unique_lines = random.sample(unique_lines, subset_size)
        print(f"Subsetted to {subset_size:,} lines for PoC")

    with open(PRETRAIN_CORPUS, 'w') as f:
        f.writelines(unique_lines)

    size_mb = os.path.getsize(PRETRAIN_CORPUS) / (1024 * 1024)
    print(f"Saved corpus: {size_mb:.1f} MB, {len(unique_lines):,} lines")


if __name__ == "__main__":
    dedup()
