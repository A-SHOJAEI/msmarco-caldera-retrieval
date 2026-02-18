# Experiment Matrix

Implemented experiment arms:

- `bm25`: lexical baseline using BM25 (Okapi variant).
- `dual_encoder_baseline`: single-stage dual encoder (shared sentence-transformer backbone with learned projection, no late interaction or curriculum).
- `caldera_full`: late interaction (MaxSim) + curriculum hard-negative mining + calibration objective / temperature scaling.
- `ablation_no_curriculum`: removes curriculum mining; uses random/in-batch negatives only.
- `ablation_cls_dot`: replaces MaxSim late interaction with CLS/pooled dot-product reranking head.
- `ablation_no_calibration`: disables calibration objective and temperature scaling; evaluates raw logits.

## Encoder

The default encoder is `sentence-transformers/all-MiniLM-L6-v2`, a distilled
BERT model producing 384-dim token embeddings, projected to the configured
`embedding_dim` via a learned linear layer. A legacy hash-based encoder is
retained for fast iteration but is not expected to produce competitive results.

## Data

Training and evaluation use the MS MARCO passage ranking dataset loaded via
the HuggingFace `datasets` library (`microsoft/ms_marco` v1.1). The pipeline
samples configurable subsets for tractability.

OOD evaluation uses a held-out portion of the dev split (not an external
dataset). This is an honest proxy for distribution shift within the same
task; true OOD evaluation would require an external benchmark.
