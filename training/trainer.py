"""
Training loop for Sparse MoE Transformer.

Features:
  - Mixed precision (torch.cuda.amp)
  - Gradient clipping
  - Learning rate warmup + cosine decay
  - Perplexity tracking
  - Expert utilisation monitoring
  - Weights & Biases logging (optional)
  - Checkpoint saving/loading
"""

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
import math
import time
import os
from pathlib import Path
from typing import Optional

# ─────────────────────────────────────────────────────────────
# LR SCHEDULE: linear warmup → cosine decay
# ─────────────────────────────────────────────────────────────

def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    if step > max_steps:
        return min_lr
    # cosine decay
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ─────────────────────────────────────────────────────────────
# EXPERT UTILISATION HOOK
# ─────────────────────────────────────────────────────────────

class ExpertUtilisationTracker:
    """
    Tracks how many tokens each expert receives per step.
    Ideal: uniform distribution (each expert gets ~1/N of tokens).
    Expert collapse: one expert dominates.
    """

    def __init__(self, n_experts: int):
        self.n_experts = n_experts
        self.counts    = torch.zeros(n_experts)

    def update(self, model):
        """Attach forward hooks to all MoE layers and accumulate counts."""
        self.counts.zero_()

        def make_hook(layer_idx):
            def hook(module, input, output):
                # output = (tensor, aux_loss) — re-derive routing
                x_flat  = input[0].view(-1, input[0].shape[-1])
                logits  = module.router(x_flat)
                top_idx = logits.argmax(dim=-1)           # [N]
                for e in range(self.n_experts):
                    self.counts[e] += (top_idx == e).sum().item()
            return hook

        handles = []
        for i, block in enumerate(model.blocks):
            h = block.moe.register_forward_hook(make_hook(i))
            handles.append(h)
        return handles

    def remove_hooks(self, handles):
        for h in handles:
            h.remove()

    def load_imbalance(self) -> float:
        """Returns coefficient of variation — 0 = perfectly balanced."""
        if self.counts.sum() == 0:
            return 0.0
        mean = self.counts.mean()
        std  = self.counts.std()
        return (std / mean).item()


# ─────────────────────────────────────────────────────────────
# MAIN TRAINER
# ─────────────────────────────────────────────────────────────

class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        # Optimiser
        max_lr:       float = 3e-4,
        min_lr:       float = 3e-5,
        weight_decay: float = 0.1,
        # Schedule
        warmup_steps: int   = 500,
        max_steps:    int   = 10_000,
        eval_every:   int   = 200,
        save_every:   int   = 1000,
        # System
        grad_clip:    float = 1.0,
        use_amp:      bool  = True,
        checkpoint_dir: str = "checkpoints",
        use_wandb:    bool  = False,
        wandb_project: str  = "sparse-moe",
    ):
        self.model        = model
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.max_lr       = max_lr
        self.min_lr       = min_lr
        self.warmup_steps = warmup_steps
        self.max_steps    = max_steps
        self.eval_every   = eval_every
        self.save_every   = save_every
        self.grad_clip    = grad_clip
        self.use_amp      = use_amp and torch.cuda.is_available()
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model  = self.model.to(self.device)

        # Separate weight decay for biases/norms (don't decay these)
        decay_params    = [p for n, p in model.named_parameters() if p.dim() >= 2]
        no_decay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
        self.optimizer  = torch.optim.AdamW([
            {"params": decay_params,    "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ], lr=max_lr, betas=(0.9, 0.95))

        self.scaler  = GradScaler() if self.use_amp else None
        self.tracker = ExpertUtilisationTracker(model.cfg.n_experts)

        self.use_wandb = use_wandb
        if use_wandb:
            try:
                import wandb
                wandb.init(project=wandb_project, config=vars(model.cfg))
                self.wandb = wandb
            except ImportError:
                print("[W&B] wandb not installed — skipping. Run: pip install wandb")
                self.use_wandb = False

        print(f"\n[Trainer] Device: {self.device}")
        print(f"[Trainer] Model params: {sum(p.numel() for p in model.parameters()):,}")
        print(f"[Trainer] AMP: {self.use_amp}")

    # ── Evaluation ─────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, max_batches: int = 50) -> dict:
        self.model.eval()
        total_loss = 0.0
        n_batches  = 0

        for x, y in self.val_loader:
            if n_batches >= max_batches:
                break
            x, y = x.to(self.device), y.to(self.device)
            with autocast(enabled=self.use_amp):
                _, loss = self.model(x, targets=y)
            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / max(n_batches, 1)
        return {
            "val_loss":       avg_loss,
            "val_perplexity": math.exp(min(avg_loss, 20)),
        }

    # ── Training loop ──────────────────────────────────────

    def train(self):
        self.model.train()
        step         = 0
        train_iter   = iter(self.train_loader)
        best_val_ppl = float("inf")
        t0           = time.time()

        print(f"\n[Trainer] Starting training for {self.max_steps} steps\n")

        while step < self.max_steps:
            # Fetch next batch (cycle through loader)
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                x, y = next(train_iter)

            x, y = x.to(self.device), y.to(self.device)

            # ── LR update ────────────────────────────────
            lr = get_lr(step, self.warmup_steps, self.max_steps, self.max_lr, self.min_lr)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            # ── Forward pass ─────────────────────────────
            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp:
                with autocast():
                    logits, loss = self.model(x, targets=y)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, loss = self.model(x, targets=y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            # ── Logging ──────────────────────────────────
            if step % 50 == 0:
                elapsed = time.time() - t0
                ppl     = math.exp(min(loss.item(), 20))
                print(
                    f"step {step:5d} | loss {loss.item():.4f} | ppl {ppl:.1f} "
                    f"| lr {lr:.2e} | {elapsed:.1f}s"
                )
                t0 = time.time()

                if self.use_wandb:
                    self.wandb.log({"train/loss": loss.item(), "train/ppl": ppl, "lr": lr}, step=step)

            # ── Evaluation ───────────────────────────────
            if step > 0 and step % self.eval_every == 0:
                val_metrics = self.evaluate()
                print(f"\n  ── Val loss: {val_metrics['val_loss']:.4f} | Val PPL: {val_metrics['val_perplexity']:.1f} ──\n")

                if self.use_wandb:
                    self.wandb.log(val_metrics, step=step)

                # Save best checkpoint
                if val_metrics["val_perplexity"] < best_val_ppl:
                    best_val_ppl = val_metrics["val_perplexity"]
                    self.save_checkpoint(step, val_metrics, tag="best")

                self.model.train()

            # ── Periodic checkpoint ───────────────────────
            if step > 0 and step % self.save_every == 0:
                self.save_checkpoint(step, {})

            step += 1

        print(f"\n[Trainer] Training complete. Best val PPL: {best_val_ppl:.1f}")

    # ── Checkpointing ──────────────────────────────────────

    def save_checkpoint(self, step: int, metrics: dict, tag: str = ""):
        fname = f"ckpt_step{step}{'_' + tag if tag else ''}.pt"
        path  = self.checkpoint_dir / fname
        torch.save({
            "step":       step,
            "model":      self.model.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "metrics":    metrics,
            "config":     self.model.cfg,
        }, path)
        print(f"[Trainer] Checkpoint saved → {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        print(f"[Trainer] Loaded checkpoint from step {ckpt['step']}")
        return ckpt["step"]
