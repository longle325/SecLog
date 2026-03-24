"""
Train a custom BPE tokenizer on security logs.
Paper uses vocab=29,952. We follow that.
"""

import os
import sys
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors, decoders

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PRETRAIN_CORPUS, TOKENIZER_DIR

VOCAB_SIZE = 29_952
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def train():
    os.makedirs(TOKENIZER_DIR, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=True,
    )

    print(f"Training BPE tokenizer on {PRETRAIN_CORPUS}...")
    print(f"Target vocab size: {VOCAB_SIZE}")
    tokenizer.train([PRETRAIN_CORPUS], trainer=trainer)

    # Add post-processor for [CLS] and [SEP]
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[
            ("[CLS]", tokenizer.token_to_id("[CLS]")),
            ("[SEP]", tokenizer.token_to_id("[SEP]")),
        ],
    )

    output_path = os.path.join(TOKENIZER_DIR, "tokenizer.json")
    tokenizer.save(output_path)
    print(f"Saved tokenizer to {output_path}")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")

    # Test tokenization on sample security logs
    test_logs = [
        "dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        "instruction cache parity error corrected",
        "postfix/postdrop[10896]: warning: unable to look up public/pickup: No such file or directory",
        "TTY=unknown ; PWD=/home/user ; USER=root",
    ]
    print("\n--- Tokenization samples ---")
    for log in test_logs:
        encoded = tokenizer.encode(log)
        print(f"Input:  {log}")
        print(f"Tokens: {encoded.tokens[:20]}{'...' if len(encoded.tokens) > 20 else ''}")
        print(f"Count:  {len(encoded.tokens)}")
        print()


if __name__ == "__main__":
    train()
