"""
Central path configuration for SecEncoder reproduction pipeline.
All paths are relative to PROJECT_ROOT (auto-detected).
"""

import os

# Auto-detect project root (parent of scripts/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Raw data directories
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
HDFS_DIR = os.path.join(DATA_DIR, "HDFS_v1")
HDFS_PREPROCESSED_DIR = os.path.join(HDFS_DIR, "preprocessed")
HDFS_RAW_LOG = os.path.join(HDFS_DIR, "HDFS.log")
BGL_RAW_LOG = os.path.join(DATA_DIR, "BGL", "BGL.log")
THUNDERBIRD_RAW_LOG = os.path.join(DATA_DIR, "Thunderbird", "Thunderbird.log")

# Processed data
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
HDFS_PROCESSED_DIR = os.path.join(PROCESSED_DIR, "hdfs")
BGL_PROCESSED_DIR = os.path.join(PROCESSED_DIR, "bgl")
THUNDERBIRD_PROCESSED_DIR = os.path.join(PROCESSED_DIR, "thunderbird")
PRETRAIN_CORPUS = os.path.join(PROCESSED_DIR, "pretrain_corpus.txt")

# Models
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
TOKENIZER_DIR = os.path.join(MODELS_DIR, "tokenizer")
TOKENIZER_FILE = os.path.join(TOKENIZER_DIR, "tokenizer.json")
SECENCODER_DIR = os.path.join(MODELS_DIR, "secencoder-base")

# Embeddings & results
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Training config
TRAIN_CONFIG = os.path.join(PROJECT_ROOT, "configs", "pretrain_base.yaml")
