"""
Sparse Mixture-of-Experts Transformer
Replicates Google Switch Transformer architecture (Fedus et al., 2021)
https://arxiv.org/abs/2101.03961
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple
import math


@dataclass
class MoEConfig:
    vocab_size: int = 50257          # GPT-2 tokenizer vocab size
    d_model: int = 256               # embedding dimension
    n_heads: int = 8                 # attention heads
    n_layers: int = 4                # transformer layers
    d_ff: int = 1024                 # feedforward hidden dim
    n_experts: int = 8               # number of experts
    top_k: int = 1                   # experts activated per token (Switch = 1)
    max_seq_len: int = 256           # max sequence length
    dropout: float = 0.1
    aux_loss_coef: float = 0.01      # load balancing loss weight
    expert_capacity_factor: float = 1.25  # buffer for expert overflow


# ─────────────────────────────────────────────────────────────
# 1. TOKEN + POSITIONAL EMBEDDINGS
# ─────────────────────────────────────────────────────────────

class Embeddings(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb   = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.dropout   = nn.Dropout(cfg.dropout)
        self.d_model   = cfg.d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0)
        emb = self.token_emb(x) * math.sqrt(self.d_model) + self.pos_emb(positions)
        return self.dropout(emb)


# ─────────────────────────────────────────────────────────────
# 2. MULTI-HEAD SELF-ATTENTION
# ─────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_head  = cfg.d_model // cfg.n_heads

        self.qkv     = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout  = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        Q, K, V = self.qkv(x).split(C, dim=-1)

        def reshape(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        Q, K, V = reshape(Q), reshape(K), reshape(V)

        scale  = math.sqrt(self.d_head)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale   # [B, H, T, T]

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn   = self.dropout(F.softmax(scores, dim=-1))
        out    = torch.matmul(attn, V)                           # [B, H, T, d_head]
        out    = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


# ─────────────────────────────────────────────────────────────
# 3. EXPERT (standard FFN)
# ─────────────────────────────────────────────────────────────

class Expert(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────
# 4. SPARSE MOE LAYER  (the core contribution)
# ─────────────────────────────────────────────────────────────

class SparseMoELayer(nn.Module):
    """
    Switch Transformer-style sparse routing.

    For each token:
      1. Router computes logits over N experts
      2. Top-K experts are selected (K=1 in Switch Transformer)
      3. Token is processed by selected experts, outputs weighted by router prob
      4. Auxiliary load-balancing loss penalises expert collapse
    """

    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.n_experts      = cfg.n_experts
        self.top_k          = cfg.top_k
        self.capacity_factor = cfg.expert_capacity_factor

        self.experts = nn.ModuleList([Expert(cfg) for _ in range(cfg.n_experts)])
        self.router  = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, T, d_model]
        Returns:
            output:   [B, T, d_model]
            aux_loss: scalar — load balancing loss
        """
        B, T, d = x.shape
        N = B * T

        # Flatten to tokens
        x_flat = x.view(N, d)                                  # [N, d]

        # ── Router ──────────────────────────────────────────
        logits      = self.router(x_flat)                      # [N, E]
        probs       = F.softmax(logits, dim=-1)                # [N, E]
        top_k_probs, top_k_idx = probs.topk(self.top_k, dim=-1)  # [N, K]

        # Normalise selected probabilities
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        # ── Aux load-balancing loss (Switch Transformer §2.1) ──
        # f_i  = fraction of tokens routed to expert i
        # P_i  = average router prob for expert i
        # loss = E * sum(f_i * P_i)   — minimised when load is uniform
        expert_mask = F.one_hot(top_k_idx[:, 0], self.n_experts).float()  # [N, E]
        f_i   = expert_mask.mean(dim=0)          # [E]
        P_i   = probs.mean(dim=0)                # [E]
        aux_loss = self.n_experts * (f_i * P_i).sum()

        # ── Dispatch tokens to experts ──────────────────────
        output = torch.zeros_like(x_flat)        # [N, d]

        for k in range(self.top_k):
            expert_ids = top_k_idx[:, k]         # [N]
            gate_vals  = top_k_probs[:, k]       # [N]

            for e_idx, expert in enumerate(self.experts):
                token_mask = (expert_ids == e_idx)
                if not token_mask.any():
                    continue

                # Capacity limiting (prevents slow experts from blocking)
                capacity   = max(1, int(self.capacity_factor * N / self.n_experts))
                selected   = token_mask.nonzero(as_tuple=True)[0][:capacity]

                expert_in  = x_flat[selected]                  # [cap, d]
                expert_out = expert(expert_in)                  # [cap, d]
                output[selected] += gate_vals[selected].unsqueeze(-1) * expert_out

        return output.view(B, T, d), aux_loss


# ─────────────────────────────────────────────────────────────
# 5. TRANSFORMER BLOCK (Attention + MoE-FFN)
# ─────────────────────────────────────────────────────────────

class MoETransformerBlock(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.d_model)
        self.moe  = SparseMoELayer(cfg)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        # Pre-LN architecture (more stable training)
        x = x + self.attn(self.ln1(x), mask)
        moe_out, aux_loss = self.moe(self.ln2(x))
        x = x + moe_out
        return x, aux_loss


# ─────────────────────────────────────────────────────────────
# 6. FULL SPARSE MOE TRANSFORMER
# ─────────────────────────────────────────────────────────────

class SparseMoETransformer(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg     = cfg
        self.embed   = Embeddings(cfg)
        self.blocks  = nn.ModuleList([MoETransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f    = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying (standard in LMs)
        self.lm_head.weight = self.embed.token_emb.weight

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets:   Optional[torch.Tensor] = None,
        mask:      Optional[torch.Tensor] = None,
    ):
        x = self.embed(input_ids)                     # [B, T, d]

        total_aux_loss = 0.0
        for block in self.blocks:
            x, aux_loss = block(x, mask)
            total_aux_loss += aux_loss

        x      = self.ln_f(x)
        logits = self.lm_head(x)                      # [B, T, vocab]

        loss = None
        if targets is not None:
            # Language modelling loss
            lm_loss = F.cross_entropy(
                logits.view(-1, self.cfg.vocab_size),
                targets.view(-1),
                ignore_index=-1,
            )
            loss = lm_loss + self.cfg.aux_loss_coef * total_aux_loss

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs  = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

    def num_parameters(self) -> dict:
        total   = sum(p.numel() for p in self.parameters())
        active  = sum(
            p.numel() for name, p in self.named_parameters()
            if 'experts' not in name or any(f'experts.0' in name for _ in [0])
        )
        return {"total": total, "active_per_token": active}
