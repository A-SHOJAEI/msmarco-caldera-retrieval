# msmarco-caldera-retrieval

CALDERA-style calibrated dense retrieval for MS MARCO passage ranking.

## Overview

This project implements a multi-stage retrieval pipeline that combines:

1. **Dense first-stage retrieval** -- a dual-encoder using a pretrained sentence-transformer backbone (`all-MiniLM-L6-v2`).
2. **Late-interaction reranking** -- ColBERT-style MaxSim over token embeddings.
3. **Curriculum hard-negative training** -- staged mixing of mined hard negatives (easy, medium, hard fractions).
4. **Score calibration** -- a BCE objective during reranker training plus post-hoc temperature scaling via LBFGS.

The goal is to study quality, calibration, and efficiency tradeoffs against lexical and dense baselines on the MS MARCO passage ranking task.

## Data

All data is loaded from the official [MS MARCO](https://microsoft.github.io/msmarco/) passage ranking dataset via the HuggingFace `datasets` library (`microsoft/ms_marco` v1.1). No synthetic data is used. The pipeline samples configurable subsets for tractability on a single GPU.

OOD evaluation uses a held-out portion of the MS MARCO dev split, not an external dataset. This is documented honestly as a within-task distribution split, not a cross-domain benchmark.

## Baselines and Ablations

| Experiment | Description |
|---|---|
| `bm25` | Lexical baseline (Okapi BM25) |
| `dual_encoder_baseline` | Single-stage dense retrieval (no reranking) |
| `caldera_full` | MaxSim reranker + curriculum + calibration |
| `ablation_no_curriculum` | Removes curriculum hard-negative mining |
| `ablation_cls_dot` | Replaces MaxSim with pooled dot-product head |
| `ablation_no_calibration` | Disables calibration objective and temperature scaling |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Smoke test (small subset, ~5k train, ~500 dev)
PYTHONPATH=src python scripts/data.py --config configs/smoke.yaml
PYTHONPATH=src python scripts/train.py --config configs/smoke.yaml
PYTHONPATH=src python scripts/eval.py --config configs/smoke.yaml
PYTHONPATH=src python scripts/report.py --config configs/smoke.yaml

# Full run (larger subset, requires GPU with sufficient VRAM)
PYTHONPATH=src python scripts/data.py --config configs/full.yaml
PYTHONPATH=src python scripts/train.py --config configs/full.yaml
PYTHONPATH=src python scripts/eval.py --config configs/full.yaml
PYTHONPATH=src python scripts/report.py --config configs/full.yaml
```

Or using `make`:

```bash
make setup
make all                          # smoke test
make all CONFIG=configs/full.yaml # full run
```

Results are written to `artifacts/results.json` and `artifacts/report.md`.

## Evaluation Metrics

- **MRR@10**: Mean Reciprocal Rank at depth 10
- **nDCG@10**: Normalized Discounted Cumulative Gain at depth 10
- **Recall@100**: Fraction of relevant passages retrieved in top 100
- **ECE**: Expected Calibration Error (10-bin)
- **Brier**: Brier score for probability calibration
- **p95 Latency**: 95th-percentile query latency in milliseconds
- **QPS**: Queries per second throughput
- **GPU Memory**: Peak GPU memory allocation in MB

Statistical significance is assessed via paired bootstrap testing (configurable number of bootstrap samples).

## Results

No pre-computed results are shipped with this repository. Run the pipeline to generate results on your hardware. Results depend on the data subset size, number of training epochs, and hardware.

## Reproducibility

- Global seed (default 1337) with deterministic PyTorch/cuDNN settings
- Config snapshot saved to `artifacts/config.snapshot.json`
- Training metadata saved to `artifacts/training_summary.json`

## Limitations

- The sentence-transformer backbone is a lightweight model (MiniLM); results will not match larger transformer retrievers or production-scale systems.
- Corpus is limited to passages present in the sampled training/dev data, not the full 8.8M MS MARCO collection. This makes absolute numbers not directly comparable to leaderboard entries.
- OOD evaluation is a within-task split, not a true cross-domain benchmark.
- Calibration metrics are computed on dev-derived pairs and may be optimistic.
- Efficiency numbers are single-process Python measurements, not production serving benchmarks.

## Project Structure

```
configs/          -- YAML experiment configs (smoke, full)
docs/             -- Experiment documentation
scripts/          -- Entry-point scripts (data, train, eval, report)
src/              -- Main package
  msmarco_caldera_retrieval/
    data/         -- Data loading and preparation (HuggingFace datasets)
    models/       -- Encoder, retriever, and reranker architectures
    utils/        -- I/O and reproducibility utilities
    config.py     -- Configuration management
    evaluation.py -- Evaluation pipeline
    metrics.py    -- Ranking and calibration metrics
    reporting.py  -- Markdown report generation
    training.py   -- Training loops
artifacts/        -- Generated outputs (gitignored)
```
