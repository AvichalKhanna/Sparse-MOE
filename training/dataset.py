"""
WikiText-103 Dataset + DataLoader
Handles downloading, tokenisation, and batching for language modelling.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional
import os


class WikiTextDataset(Dataset):
    """
    Character or token-level dataset for language modelling.
    Uses HuggingFace datasets for WikiText-103.

    Splits the corpus into non-overlapping chunks of `seq_len` tokens.
    """

    def __init__(
        self,
        split: str = "train",        # "train" | "validation" | "test"
        seq_len: int = 256,
        tokenizer=None,
        max_tokens: Optional[int] = None,   # cap for quick experiments
    ):
        self.seq_len = seq_len

        print(f"[Dataset] Loading WikiText-103 ({split})...")
        from datasets import load_dataset
        raw = load_dataset("wikitext", "wikitext-103-v1", split=split)

        # Concatenate all text
        text = "\n\n".join(raw["text"])

        if tokenizer is not None:
            # HuggingFace tokenizer (GPT-2 BPE)
            print(f"[Dataset] Tokenising with {tokenizer.__class__.__name__}...")
            tokens = tokenizer.encode(text[:2_000_000])
            self.data = torch.tensor(tokens, dtype=torch.long)
        else:
            # Fallback: character-level (for quick testing, no tokenizer needed)
            print("[Dataset] Using character-level encoding (no tokenizer provided)")
            chars   = sorted(set(text))
            ch2idx  = {c: i for i, c in enumerate(chars)}
            tokens  = [ch2idx[c] for c in text]
            self.data   = torch.tensor(tokens, dtype=torch.long)
            self.ch2idx = ch2idx
            self.idx2ch = {i: c for c, i in ch2idx.items()}
            print(f"[Dataset] Vocab size (char-level): {len(chars)}")

        if max_tokens is not None:
            self.data = self.data[:max_tokens]

        # Number of complete sequences
        self.n_seq = (len(self.data) - 1) // seq_len
        print(f"[Dataset] {split}: {len(self.data):,} tokens → {self.n_seq:,} sequences of len {seq_len}")

    def __len__(self):
        return self.n_seq

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end   = start + self.seq_len
        x = self.data[start:end]
        y = self.data[start + 1:end + 1]
        return x, y


def get_dataloaders(
    seq_len:    int = 256,
    batch_size: int = 32,
    tokenizer=None,
    max_train_tokens: Optional[int] = None,
    num_workers: int = 2,
):
    """Returns train and validation DataLoaders."""

    train_ds = WikiTextDataset("train",      seq_len, tokenizer, max_train_tokens)
    val_ds   = WikiTextDataset("validation", seq_len, tokenizer)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, train_ds
