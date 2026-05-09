"""
main.py — Entry point for Sparse MoE Transformer

Usage:
  python main.py                   # train with defaults
  python main.py --mode benchmark  # throughput benchmark only
  python main.py --mode generate   # text generation from checkpoint
  python main.py --quick           # fast smoke test (small data)
"""

import argparse
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from model.moe_transformer import SparseMoETransformer, MoEConfig
from training.dataset      import get_dataloaders
from training.trainer      import Trainer
from utils.benchmark       import run_comparison


def get_config(quick: bool = False) -> MoEConfig:
    """
    quick=True  → tiny model for smoke testing (no GPU needed)
    quick=False → full Switch Transformer-scale config
    """
    if quick:
        return MoEConfig(
            vocab_size=50257,
            d_model=128,
            n_heads=4,
            n_layers=2,
            d_ff=512,
            n_experts=4,
            top_k=1,
            max_seq_len=128,
            dropout=0.0,
        )
    return MoEConfig(
        vocab_size=50257,
        d_model=256,
        n_heads=8,
        n_layers=4,
        d_ff=1024,
        n_experts=8,
        top_k=1,
        max_seq_len=256,
        dropout=0.1,
        aux_loss_coef=0.01,
    )


def train(args):
    try:
        from transformers import GPT2TokenizerFast
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        vocab_size = tokenizer.vocab_size
        print(f"[Main] Using GPT-2 BPE tokenizer (vocab={vocab_size})")
    except Exception as e:
        print(f"[Main] Tokenizer not available ({e}), falling back to char-level")
        tokenizer  = None
        vocab_size = None   # dataset will set it

    cfg = get_config(quick=args.quick)

    train_loader, val_loader, train_ds = get_dataloaders(
        seq_len=cfg.max_seq_len,
        batch_size=8 if args.quick else 32,
        tokenizer=tokenizer,
        max_train_tokens=5000 if args.quick else None,
    )

    # Adjust vocab size if using char-level
    if tokenizer is None and hasattr(train_ds, 'ch2idx'):
        cfg.vocab_size = len(train_ds.ch2idx)

    model = SparseMoETransformer(cfg)
    print(f"\n[Main] Model: {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"[Main] Experts: {cfg.n_experts} | top_k={cfg.top_k} | layers={cfg.n_layers}\n")

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        max_lr=3e-4,
        min_lr=3e-5,
        warmup_steps=100 if args.quick else 500,
        max_steps=500  if args.quick else 10_000,
        eval_every=100 if args.quick else 200,
        save_every=250 if args.quick else 1000,
        use_amp=not args.quick,
        use_wandb=args.wandb,
    )

    trainer.train()


def generate_text(args):
    """Load a checkpoint and generate text."""
    try:
        from transformers import GPT2TokenizerFast
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    except:
        print("[Generate] Install transformers to use generation: pip install transformers")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(args.checkpoint, map_location=device)
    cfg    = ckpt["config"]
    model  = SparseMoETransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    prompt = input("Enter prompt: ")
    ids    = tokenizer.encode(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=100, temperature=0.8)

    print("\n[Generated]\n" + tokenizer.decode(out[0].tolist()))


def main():
    parser = argparse.ArgumentParser(description="Sparse MoE Transformer")
    parser.add_argument("--mode",       default="train", choices=["train", "benchmark", "generate"])
    parser.add_argument("--quick",      action="store_true", help="Quick smoke test with tiny model")
    parser.add_argument("--wandb",      action="store_true", help="Enable W&B logging")
    parser.add_argument("--checkpoint", default="checkpoints/ckpt_best.pt", help="Path for generation")
    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "benchmark":
        run_comparison()
    elif args.mode == "generate":
        generate_text(args)


if __name__ == "__main__":
    main()
