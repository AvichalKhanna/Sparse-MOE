# Sparse MoE Transformer
Replicates the **Google Switch Transformer** (Fedus et al., 2021) from scratch in PyTorch.

## Architecture
- Sparse Mixture-of-Experts replaces the FFN in each Transformer layer
- Router sends each token to the top-K experts only (K=1 by default)
- Auxiliary load-balancing loss prevents expert collapse
- Pre-LayerNorm, weight-tied embeddings, cosine LR schedule

## Project Structure
```
sparse_moe/
├── model/
│   ├── moe_transformer.py   # Core MoE model (SparseMoETransformer)
│   └── dense_baseline.py    # Dense Transformer for comparison
├── training/
│   ├── dataset.py           # WikiText-103 dataset + DataLoader
│   └── trainer.py           # Training loop, checkpointing, W&B logging
├── utils/
│   └── benchmark.py         # Throughput benchmark: MoE vs Dense
├── main.py                  # Entry point
└── requirements.txt
```

## Setup
```bash
pip install -r requirements.txt
```

## Usage

### Train (full run)
```bash
python main.py
```

### Quick smoke test (CPU, no dataset download)
```bash
python main.py --quick
```

### Benchmark throughput
```bash
python main.py --mode benchmark
```

### Generate text (needs checkpoint)
```bash
python main.py --mode generate --checkpoint checkpoints/ckpt_best.pt
```

### Enable Weights & Biases logging
```bash
python main.py --wandb
```

## Key Concepts

| Concept | What it means |
|---|---|
| **Sparse routing** | Each token activates only 1-2 of N experts |
| **Expert capacity** | Buffer to handle uneven token distribution |
| **Aux loss** | Penalises routing all tokens to same expert |
| **MRR@10** | Mean Reciprocal Rank — retrieval quality metric |
| **Perplexity** | Lower = better language model |

## Paper
[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
"# Sparse-MOE" 
