# TrustCKGE: Multi-Scale Trust-Guided Selective Conflict Unlearning for Continual Knowledge Graph Embedding

## Abstract

Continual knowledge graph embedding (CKGE) incrementally learns evolving KGs while preserving historical knowledge. However, existing methods mainly focus on adapting to new knowledge or preserving historical knowledge to mitigate catastrophic forgetting, overlooking potential conflicts between newly introduced and previously observed facts. More importantly, since conflicts do not necessarily indicate errors, indiscriminate preservation or removal may undermine model reliability. To address this gap, we propose TrustCKGE, a novel **trust**-guided **CKGE** framework that uses multi-scale evidence to selectively unlearn low-trust conflicting facts. Specifically, TrustCKGE retrieves query-matched conflict candidates within and across snapshots without requiring explicit timestamps or annotated conflict labels. Then, to assess the reliability of these candidates, TrustCKGE introduces a multi-scale conflict verification module that integrates normalized evidence-consistency signals into fact-level trust scores. Finally, when the trust scores and their differences satisfy the suppression criteria, TrustCKGE suppresses the lower-trust fact through embedding-level selective unlearning, while preserving useful knowledge and retaining suppressed facts for future re-evaluation. Experiments on seven CKGE datasets demonstrate that TrustCKGE consistently outperforms state-of-the-art baselines, achieving relative improvements of up to 9.45% in MRR and 3.21% in Hits@10, while a case study illustrates how the relative trustworthiness of conflicting facts, estimated from multi-scale evidence, guides selective conflict unlearning.

## Introduction

This is the PyTorch implementation of our paper:

> TrustCKGE: Multi-Scale Trust-Guided Selective Conflict Unlearning for Continual Knowledge Graph Embedding

TrustCKGE uses local, structural, and global evidence to decide which conflicting facts to unlearn as a knowledge graph evolves.

## Environment Requirements

- Python 3.11
- PyTorch 2.3.1 (CUDA-enabled build)
- NumPy
- PrettyTable
- An NVIDIA GPU with a compatible CUDA driver

## Datasets

- Benchmarks: `ENTITY`, `RELATION`, `HYBRID`, `FACT`, `graph_equal`, `graph_higher`, and `graph_lower`.

Each dataset has five snapshots (`0` to `4`). Each snapshot contains `train.txt`, `valid.txt`, and `test.txt`. Each line is a `head relation tail` triple.

## Training

With the `TrustCKGE` Conda environment set up, run from the repository root:

```bash
conda activate TrustCKGE
python main.py -dataset ENTITY -gpu 0 -save_path ./checkpoints/
```

Replace `ENTITY` with a dataset directory name. The default backbone is TransE, and the default reconstruction weight is `0.3`. Use `python main.py -h` for other options.

Logs are saved under `logs/`; checkpoints and `snapshot_metrics.csv` are saved under the specified `-save_path`. Use a new save directory for each run.
