#!/bin/bash
# SecEncoder Reproduction Pipeline
# Run from project root: bash scripts/run_pipeline.sh

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

echo "Project root: $PROJECT_ROOT"

echo "===== Step 1: Data Preprocessing ====="
python scripts/preprocessing/prepare_hdfs.py
python scripts/preprocessing/prepare_bgl.py
python scripts/preprocessing/prepare_thunderbird.py
python scripts/preprocessing/create_pretrain_corpus.py

echo "===== Step 2: Train Tokenizer ====="
python scripts/tokenizer/train_bpe.py

echo "===== Step 3: Pretrain SecEncoder-Base ====="
python scripts/training/pretrain.py

echo "===== Step 4: Extract Embeddings ====="
python scripts/evaluation/extract_embeddings.py

echo "===== Step 5: Anomaly Detection - LSTM ====="
python scripts/evaluation/anomaly_lstm.py

echo "===== Step 6: Anomaly Detection - Isolation Forest ====="
python scripts/evaluation/anomaly_isolation_forest.py

echo "===== Done! Check results/ ====="
