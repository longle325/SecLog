"""
Delimiter-aware MLM Data Collator (optimized).
Key paper insight: only mask content tokens, skip delimiters.
Pre-builds delimiter token ID set once, uses vectorized ops per batch.
"""

import torch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set
from transformers import PreTrainedTokenizerFast

DELIMITER_CHARS = set(' ,.:;[]{}()"\'/\\|=<>!@#$%^&*+~`\t\n\r')


def build_delimiter_token_ids(tokenizer: PreTrainedTokenizerFast) -> Set[int]:
    """Scan full vocab once to find all delimiter-only token IDs."""
    delimiter_ids = set(tokenizer.all_special_ids)
    for token, token_id in tokenizer.get_vocab().items():
        decoded = token.replace('Ġ', ' ').replace('Ċ', '\n')
        if len(decoded) > 0 and all(c in DELIMITER_CHARS for c in decoded):
            delimiter_ids.add(token_id)
    return delimiter_ids


@dataclass
class DelimiterAwareMLMCollator:
    """DataCollator that masks 15% of content tokens but never masks delimiters.
    Optimized: pre-computes delimiter IDs, uses vectorized torch ops."""

    tokenizer: PreTrainedTokenizerFast
    mlm_probability: float = 0.15
    _delimiter_ids_tensor: torch.Tensor = field(default=None, init=False, repr=False)

    def __post_init__(self):
        delimiter_ids = build_delimiter_token_ids(self.tokenizer)
        self._delimiter_ids_tensor = torch.tensor(sorted(delimiter_ids), dtype=torch.long)
        print(f"Delimiter-aware collator: {len(delimiter_ids)} delimiter token IDs pre-computed")

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(examples, padding=True, return_tensors="pt")
        input_ids = batch["input_ids"].clone()
        labels = batch["input_ids"].clone()

        # Vectorized delimiter check: (batch, seq) -> bool mask
        # True = non-maskable (delimiter/special/pad)
        non_maskable = torch.isin(input_ids, self._delimiter_ids_tensor)

        # Masking probability matrix
        probability_matrix = torch.full(input_ids.shape, self.mlm_probability)
        probability_matrix.masked_fill_(non_maskable, 0.0)

        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100

        # 80% [MASK], 10% random, 10% keep
        indices_replaced = torch.bernoulli(torch.full(input_ids.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.tokenizer.mask_token_id

        indices_random = torch.bernoulli(torch.full(input_ids.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), input_ids.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        batch["input_ids"] = input_ids
        batch["labels"] = labels
        return batch
