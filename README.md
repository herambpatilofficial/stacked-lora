# Stacked LoRA (SLoRA): Isolated Low-Rank Adaptation for Lifelong Knowledge Management

[![ACL Anthology](https://img.shields.io/badge/ACL%20Anthology-Paper-red)](https://aclanthology.org/2025.ijcnlp-srw.4/)   [![DOI](https://img.shields.io/badge/DOI-10.18653%2Fv1%2F2025.ijcnlp--srw.4-blue)](https://doi.org/10.18653/v1/2025.ijcnlp-srw.4)

Reference implementation for **"Stacked LoRA: Isolated Low-Rank Adaptation for Lifelong Knowledge Management"**
(Patil et al., IJCNLP-AACL 2025). All experiments run on [Modal](https://modal.com).

SLoRA eliminates catastrophic forgetting by additively composing task-specific,
**frozen** low-rank adapters on top of a frozen base model. Each task gets its own
LoRA adapter that is trained once and frozen — later tasks never overwrite prior knowledge.

## Architecture

```
W = W₀ + ΔW_base + Σₜ ΔW_stack,t

W₀         = frozen pre-trained weights
ΔW_base    = (α_base/r_base) · B_base · A_base      (Task 0, frozen after)
ΔW_stack,t = (α_stack/r_stack) · B_stack,t · A_stack,t  (Task t, frozen after)
```

### Two Application Modes

| Mode | Where | Works for | Why |
|------|-------|-----------|-----|
| **In-model** | Inside network layers | Simple models (MLP, CNN) | No residual connections to overcome |
| **Post-hoc** | Between frozen model output and classifier | Transformers (BERT, Llama) | Bypasses residual + LayerNorm dilution |

The post-hoc mode is the key insight from this reproduction: transformer residual
connections + RMSNorm dilute internal LoRA corrections by ~1000×. Placing SLoRA
outside the residual path gives it direct, undiluted influence.

```
Post-hoc architecture:
  frozen_model(x) → pool(hidden_states) → SLoRA(d,d) → classifier → logits
```

## Results

| Benchmark | Model | Avg Accuracy | Catastrophic Forgetting |
|-----------|-------|-------------|------------------------|
| Permuted-MNIST (5 tasks) | MLP | **90.75%** ± 0.13% | None (task 0 stays at ~93%) |
| NLP (4 tasks) | Llama-3.2-1B | **86.38%** | None |
| NLP (4 tasks) | BERT-base | TBD | TBD |
| Split-CIFAR100 (10 tasks) | SimpleCNN | Blocked † | — |

† CIFAR100 download throttled at ~50 kB/s from toronto.edu. Code is ready.

## Quick Start

```bash
pip install modal
modal setup

# Set up HuggingFace token for gated models
modal secret create huggingface HF_TOKEN="hf_..."

# Run experiments
modal run experiments/permuted_mnist.py      # Permuted-MNIST (T4, ~3 min)
modal run experiments/llama_nlp.py           # Llama-3.2-1B (A100, ~40 min)
modal run experiments/bert_nlp.py            # BERT-base (A100, ~20 min)
modal run experiments/split_cifar100.py      # CIFAR100 (needs volume setup)
```

## File Structure

```
slora/
├── slora/
│   ├── __init__.py
│   ├── model.py          # In-model SLoRALinear (MLP, CNN)
│   └── posthoc.py        # Post-hoc SLoRA (BERT, Llama)
├── experiments/
│   ├── permuted_mnist.py # 5 tasks, T4 GPU
│   ├── split_cifar100.py # 10 tasks, T4 GPU
│   ├── bert_nlp.py       # 4 NLP tasks, A100 GPU
│   └── llama_nlp.py      # 4 NLP tasks, A100 GPU
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Hyperparameters

| Benchmark | base_rank | base_alpha | stack_rank | stack_alpha | Epochs | Batch | LR |
|-----------|-----------|------------|------------|-------------|--------|-------|-----|
| Permuted-MNIST (in-model) | 8 | 16 | 4 | 16 | 2 | 64 | 1e-3 |
| Split-CIFAR100 (in-model) | 16 | 32 | 8 | 16 | 50 | 64 | 1e-3 |
| BERT NLP (post-hoc) | 64 | 128 | 32 | 64 | 5 | 16 | 3e-3 |
| Llama NLP (post-hoc) | 64 | 128 | 32 | 64 | 5 | 16 | 3e-3 |

## Key Insights from Reproduction

1. **Post-hoc SLoRA is critical for transformers.** The residual connections + RMSNorm
   in transformers attenuate internal LoRA corrections by orders of magnitude.
   Applying SLoRA outside the residual path solves this completely.

2. **Task IDs are required at inference** (TIL setting). Without knowing which task
   is being evaluated, multi-task accuracy degrades.

3. **Permuted-MNIST works out of the box** with the paper's reported hyperparameters.

## Citation

```bibtex
@inproceedings{patil2025stacked,
  title={Stacked LoRA: Isolated Low-Rank Adaptation for Lifelong Knowledge Management},
  author={Patil, Heramb Vivek and Sanam, Vaishnavee and Atre, Minakshi Pradeep},
  booktitle={Proceedings of the IJCNLP-AACL Student Research Workshop},
  year={2025}
}
```
