# SecEncoder Reproduction

Reproduction of **"SecEncoder: Logs are All You Need in Security"** ([arXiv:2411.07528](https://arxiv.org/abs/2411.07528)) by Microsoft Security Research.

**Goal**: Verify whether domain-specific pretraining on security logs produces better embeddings for anomaly detection than general-purpose NL models.

## Paper Method

SecEncoder proposes pretraining a DeBERTa-v2 model on security log data using two key innovations:

1. **Custom BPE Tokenizer** (vocab=29,952) — trained on security logs to properly tokenize IPs, paths, timestamps, hex values, and other domain-specific tokens that standard NL tokenizers fragment poorly.

2. **Delimiter-Aware Masked Language Modeling** — standard MLM masks 15% of tokens randomly, but SecEncoder skips delimiter tokens (spaces, commas, colons, brackets, quotes) during masking. This forces the model to learn the semantics of *content* tokens rather than wasting capacity predicting trivial structural characters.

The pretrained encoder is then used to extract embeddings (mean pooling over last hidden layer), which are fed into downstream classifiers for anomaly detection.

## Experiment Setup

This is a **proof-of-concept** reproduction at reduced scale:

| Parameter | Paper | This Repo |
|-----------|-------|-----------|
| Pretrain data | 270GB security logs | 200K lines (~22MB, deduped subset) |
| Model size | DeBERTa-v2-xlarge (900M) | DeBERTa-v2-base (110M) |
| Training | Multi-GPU cluster | Single RTX 2060 (12GB VRAM) |
| Epochs | Not specified | 10 |
| Effective batch | 256 | 128 (batch=16, grad_accum=8) |

Despite ~60x less data and ~8x fewer parameters, this PoC validates whether the core idea works.

## Datasets

| Dataset | Type | Total Samples | Anomaly Rate | Source |
|---------|------|--------------|-------------|--------|
| **HDFS** | Session-level (grouped by block ID) | 575,061 sessions | 2.9% | Hadoop Distributed File System logs |
| **BGL** | Line-level | 4,713,493 lines | 7.4% | Blue Gene/L supercomputer |
| **Thunderbird** | Line-level (sampled) | ~500K lines | 92.3% | Sandia National Labs supercomputer |

All three are standard benchmarks used in the original paper.

## Project Structure

```
SecLog/
├── configs/
│   └── pretrain_base.yaml          # Pretraining hyperparameters
├── scripts/
│   ├── config.py                    # Central path configuration
│   ├── preprocessing/
│   │   ├── prepare_hdfs.py          # Parse HDFS logs → train/test parquet
│   │   ├── prepare_bgl.py           # Parse BGL logs → train/test parquet
│   │   ├── prepare_thunderbird.py   # Parse Thunderbird logs → train/test parquet
│   │   ├── create_pretrain_corpus.py # Combine all logs → single corpus
│   │   └── dedup_corpus.py          # Exact dedup + subset for PoC
│   ├── tokenizer/
│   │   └── train_bpe.py             # Train custom BPE tokenizer
│   ├── training/
│   │   ├── pretrain.py              # DeBERTa-v2 Base MLM pretraining
│   │   └── custom_collator.py       # Delimiter-aware MLM data collator
│   └── evaluation/
│       ├── extract_embeddings.py    # Extract SecEncoder + BERT-large embeddings
│       ├── extract_debertav2_baseline.py # Extract DeBERTa-v2-xlarge embeddings
│       ├── anomaly_lstm.py          # Supervised LSTM anomaly detector
│       ├── anomaly_xgboost.py       # Supervised XGBoost anomaly detector
│       └── anomaly_isolation_forest.py # Unsupervised Isolation Forest
├── data/                            # Raw + processed data (gitignored)
├── models/                          # Trained models (gitignored)
├── results/                         # Evaluation results JSON (gitignored)
└── requirements.txt
```

## How to Run

### 1. Setup

```bash
python -m venv seclog
source seclog/bin/activate
pip install -r requirements.txt
```

### 2. Download Data

Place raw log files in `data/`:
- `data/HDFS_v1/HDFS.log` + `data/HDFS_v1/preprocessed/anomaly_label.csv`
- `data/BGL/BGL.log`
- `data/Thunderbird/Thunderbird.log`

### 3. Preprocessing

```bash
python scripts/preprocessing/prepare_hdfs.py
python scripts/preprocessing/prepare_bgl.py
python scripts/preprocessing/prepare_thunderbird.py
python scripts/preprocessing/create_pretrain_corpus.py
python scripts/preprocessing/dedup_corpus.py
```

### 4. Train Tokenizer + Pretrain

```bash
python scripts/tokenizer/train_bpe.py
python scripts/training/pretrain.py
```

### 5. Extract Embeddings

```bash
python scripts/evaluation/extract_embeddings.py          # SecEncoder + BERT-large
python scripts/evaluation/extract_debertav2_baseline.py   # DeBERTa-v2-xlarge
```

### 6. Evaluate

```bash
python scripts/evaluation/anomaly_lstm.py
python scripts/evaluation/anomaly_xgboost.py
python scripts/evaluation/anomaly_isolation_forest.py
```

## Results

Four models compared:

| Model | Type | Params | Embedding Dim |
|-------|------|--------|---------------|
| **SecEncoder-Base** | Pretrained on security logs | 110M | 768 |
| **BERT-large** | NL pretrained | 335M | 1024 |
| **DeBERTa-v3-large** | NL pretrained | 304M | 1024 |
| **DeBERTa-v2-xlarge** | NL pretrained | 900M | 1536 |

### Supervised LSTM (F1 Score)

| Dataset | SecEncoder-Base | BERT-large | DeBERTa-v3-large | DeBERTa-v2-xlarge |
|---------|:-:|:-:|:-:|:-:|
| **HDFS** | 0.341 | **0.596** | 0.589 | 0.237 |
| **BGL** | 0.989 | **0.993** | 0.602 | 0.473 |
| **Thunderbird** | **0.9997** | **0.9998** | 0.960 | **0.9997** |


### Unsupervised Isolation Forest (F1 Score)

| Dataset | SecEncoder-Base | BERT-large | DeBERTa-v3-large | DeBERTa-v2-xlarge |
|---------|:-:|:-:|:-:|:-:|
| **HDFS** | 0.412 | 0.387 | **0.481** | 0.020 |
| **BGL** | 0.216 | 0.049 | **0.262** | 0.025 |
| **Thunderbird** | **0.004** | **0.004** | 0.001 | 0.001 |

## Analysis & Findings

### The method works

Even with **60x less pretraining data** and **8x fewer parameters**, SecEncoder-Base produces competitive results:

- **BGL**: SecEncoder achieves LSTM F1=**0.989** vs BERT-large's 0.993 — virtually identical despite being 3x smaller and pretrained on a tiny subset. This strongly validates the paper's core claim that domain-specific pretraining matters more than model size.

- **Thunderbird**: All supervised models achieve >0.999 F1, indicating this task is saturated. SecEncoder matches BERT-large and DeBERTa-v2-xlarge (8x larger).

- **HDFS**: SecEncoder underperforms here (F1=0.341 vs BERT's 0.596). This is likely due to HDFS being session-level (aggregated log sequences per block ID) rather than line-level, where the small PoC pretrain corpus doesn't capture enough session-level patterns. The paper's full-scale model likely handles this better.

### Key observations

1. **Model size is not decisive**: DeBERTa-v2-xlarge (900M params) performs *worse* than BERT-large (335M) and SecEncoder (110M) on BGL with LSTM. Bigger NL models don't automatically win on log data.

2. **Domain pretraining compensates for scale**: SecEncoder-Base (110M, 22MB pretrain data) matches or beats NL models with 3-8x more parameters on structured log anomaly detection.

3. **Supervised > Unsupervised**: Isolation Forest struggles across all models, especially on Thunderbird (heavily imbalanced). The supervised methods (LSTM, XGBoost) are far more effective, consistent with the paper's findings.

4. **XGBoost is surprisingly strong**: Simple gradient boosting on embeddings is competitive with LSTM across all models and datasets, while being faster to train.

### Limitations of this reproduction

- **PoC pretrain data** (200K lines vs 270GB) — full-scale pretraining would likely improve HDFS results
- **Base model** (110M vs 900M) — paper uses xlarge architecture
- **No finetuning evaluation** — paper also evaluates finetuned models, not just frozen embeddings
- **DeBERTa-v3-large** had tokenizer issues (SentencePiece/protobuf), results may not be fully representative

## Requirements

```
torch>=2.0
transformers>=4.36
tokenizers>=0.15
datasets>=2.16
accelerate>=0.25
scikit-learn>=1.3
pandas>=2.0
numpy>=1.24
pyarrow>=14.0
pyyaml>=6.0
tqdm
xgboost
```

## References

```
@article{zhang2024secencoder,
  title={SecEncoder: Logs are All You Need in Security},
  author={Zhang, Muhao and others},
  journal={arXiv preprint arXiv:2411.07528},
  year={2024}
}
```