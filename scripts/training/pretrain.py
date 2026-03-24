"""
Pretrain DeBERTa-v2 Base from scratch on security logs with delimiter-aware MLM.
Optimized for single consumer GPU (24GB VRAM).
"""

import os
import sys
import yaml
import torch
from datasets import load_dataset
from transformers import (
    DebertaV2Config,
    DebertaV2ForMaskedLM,
    PreTrainedTokenizerFast,
    TrainingArguments,
    Trainer,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRAIN_CONFIG, TOKENIZER_FILE, PRETRAIN_CORPUS, SECENCODER_DIR
from training.custom_collator import DelimiterAwareMLMCollator


def load_config():
    with open(TRAIN_CONFIG) as f:
        return yaml.safe_load(f)


def build_tokenizer():
    """Load custom BPE tokenizer and wrap for HuggingFace."""
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=TOKENIZER_FILE,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    return tokenizer


def build_model(tokenizer, cfg):
    """Build DeBERTa-v2 Base from scratch."""
    config = DebertaV2Config(
        vocab_size=tokenizer.vocab_size,
        hidden_size=cfg.get("hidden_size", 768),
        num_hidden_layers=cfg.get("num_hidden_layers", 12),
        num_attention_heads=cfg.get("num_attention_heads", 12),
        intermediate_size=cfg.get("intermediate_size", 3072),
        max_position_embeddings=cfg.get("max_position_embeddings", 512),
        type_vocab_size=0,
        relative_attention=True,
        position_buckets=256,
        pos_att_type=["p2c", "c2p"],
    )
    model = DebertaV2ForMaskedLM(config)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count/1e6:.1f}M")
    return model


def tokenize_function(examples, tokenizer, max_length):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        return_special_tokens_mask=True,
    )


def main():
    cfg = load_config()
    print(f"Config: {cfg}")

    tokenizer = build_tokenizer()
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    model = build_model(tokenizer, cfg)

    # Load corpus as HuggingFace dataset
    dataset = load_dataset("text", data_files={"train": PRETRAIN_CORPUS}, split="train")
    print(f"Corpus size: {len(dataset):,} lines")

    # Tokenize
    max_length = cfg.get("max_length", 512)
    tokenized = dataset.map(
        lambda ex: tokenize_function(ex, tokenizer, max_length),
        batched=True,
        remove_columns=["text"],
        num_proc=4,
        desc="Tokenizing",
    )

    # Data collator with delimiter-aware masking
    collator = DelimiterAwareMLMCollator(
        tokenizer=tokenizer,
        mlm_probability=cfg.get("mlm_probability", 0.15),
    )

    training_args = TrainingArguments(
        output_dir=SECENCODER_DIR,
        num_train_epochs=cfg.get("num_train_epochs", 3),
        per_device_train_batch_size=cfg.get("batch_size", 8),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 32),
        learning_rate=cfg.get("learning_rate", 1e-4),
        weight_decay=cfg.get("weight_decay", 0.01),
        warmup_steps=cfg.get("warmup_steps", 10000),
        lr_scheduler_type="linear",
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        save_steps=5000,
        save_total_limit=3,
        dataloader_num_workers=4,
        gradient_checkpointing=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=collator,
    )

    print("Starting pretraining...")
    trainer.train()
    trainer.save_model(SECENCODER_DIR)
    tokenizer.save_pretrained(SECENCODER_DIR)
    print(f"Model saved to {SECENCODER_DIR}")


if __name__ == "__main__":
    main()
