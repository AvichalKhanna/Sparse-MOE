"""
Dense Transformer Baseline
Identical architecture to SparseMoETransformer but with a single FFN per layer.
Used to measure throughput and perplexity improvements from MoE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional
from model.moe_transformer import MoEConfig, Embeddings, MultiHeadAttention


class DenseFFN(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )

    def forward(self, x):
        return self.net(x)


class DenseTransformerBlock(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.d_model)
        self.ffn  = DenseFFN(cfg)

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ffn(self.ln2(x))
        return x, torch.tensor(0.0)  # no aux loss


class DenseTransformer(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg     = cfg
        self.embed   = Embeddings(cfg)
        self.blocks  = nn.ModuleList([DenseTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f    = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.token_emb.weight

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, 0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, 0.0, 0.02)

    def forward(self, input_ids, targets=None, mask=None):
        x = self.embed(input_ids)
        for block in self.blocks:
            x, _ = block(x, mask)
        x      = self.ln_f(x)
        logits = self.lm_head(x)
        loss   = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.cfg.vocab_size),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss
