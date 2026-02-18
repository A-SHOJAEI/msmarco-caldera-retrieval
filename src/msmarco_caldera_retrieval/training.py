"""Training loops for CALDERA retrieval experiments.

Supports two encoder backends:
  - ``hash``: lightweight MD5-bucketed embeddings (fast iteration, weak quality)
  - ``transformer``: pretrained sentence-transformer backbone (real quality)

The training pipeline follows:
  1. Train a dual-encoder retriever (pairwise + in-batch contrastive loss)
  2. For each CALDERA experiment, deep-copy the dual encoder and wrap it
     in a LateInteractionReranker, then fine-tune with:
       - Curriculum hard-negative mining (staged hard-neg fraction)
       - MaxSim or CLS-dot reranking head
       - Optional calibration (BCE + post-hoc temperature scaling)
"""

from __future__ import annotations

import copy
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from msmarco_caldera_retrieval.data.datasets import DatasetBundle, TrainSample
from msmarco_caldera_retrieval.models.retrievers import DualEncoderRetriever, LateInteractionReranker
from msmarco_caldera_retrieval.models.text import collate_texts
from msmarco_caldera_retrieval.utils.io_utils import utc_now_iso, write_json

logger = logging.getLogger(__name__)


@dataclass
class TrainRunResult:
    experiment: str
    checkpoint_path: str
    final_loss: float
    notes: Dict


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _build_dual_encoder(cfg: Dict) -> DualEncoderRetriever:
    enc_cfg = cfg["model"]["encoder"]
    encoder_type = enc_cfg.get("type", "hash")

    if encoder_type == "transformer":
        return DualEncoderRetriever(
            embedding_dim=int(enc_cfg["embedding_dim"]),
            dropout=float(enc_cfg["dropout"]),
            encoder_type="transformer",
            transformer_model=enc_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
            max_length=int(enc_cfg["max_length"]),
            freeze_backbone=bool(enc_cfg.get("freeze_backbone", False)),
        )
    else:
        return DualEncoderRetriever(
            vocab_buckets=int(enc_cfg["vocab_buckets"]),
            embedding_dim=int(enc_cfg["embedding_dim"]),
            dropout=float(enc_cfg["dropout"]),
            encoder_type="hash",
        )


def _sample_batches(samples: Sequence[TrainSample], batch_size: int, rng: random.Random) -> List[List[TrainSample]]:
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    shuffled = [samples[i] for i in indices]
    return [shuffled[i : i + batch_size] for i in range(0, len(shuffled), batch_size)]


def _query_negatives_for_stage(
    bundle: DatasetBundle,
    hard_negatives: Dict[str, str],
    hard_fraction: float,
    rng: random.Random,
) -> Dict[str, str]:
    selected: Dict[str, str] = {}
    for qid, negs in bundle.train_query_to_negatives.items():
        if hard_negatives.get(qid) and rng.random() < hard_fraction:
            selected[qid] = hard_negatives[qid]
        elif negs:
            selected[qid] = rng.choice(negs)
    return selected


# ---------------------------------------------------------------------------
# Transformer-path helpers
# ---------------------------------------------------------------------------

def _encode_corpus_transformer(
    model: DualEncoderRetriever,
    corpus: Dict[str, str],
    device: torch.device,
    batch_size: int,
) -> tuple[list[str], torch.Tensor]:
    """Encode corpus passages with transformer encoder in batches."""
    pids = list(corpus.keys())
    texts = [corpus[pid] for pid in pids]
    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            emb = model.encode_docs_from_text(batch_texts, device)
            chunks.append(emb)
    matrix = torch.cat(chunks, dim=0) if chunks else torch.empty((0, 1), device=device)
    return pids, matrix


def _mine_hard_negatives_transformer(
    dual_model: DualEncoderRetriever,
    bundle: DatasetBundle,
    device: torch.device,
    batch_size: int,
) -> Dict[str, str]:
    """Mine hard negatives using transformer encoder."""
    dual_model.eval()
    corpus_ids, corpus_matrix = _encode_corpus_transformer(dual_model, bundle.corpus, device, batch_size)

    hard_negatives: Dict[str, str] = {}
    with torch.no_grad():
        for qid, qtext in bundle.train_queries.items():
            q_emb = dual_model.encode_queries_from_text([qtext], device)
            scores = torch.matmul(corpus_matrix, q_emb.T).squeeze(-1)
            positives = bundle.train_query_to_positives.get(qid, set())
            ranked = torch.argsort(scores, descending=True).tolist()
            chosen = None
            for idx in ranked:
                pid = corpus_ids[idx]
                if pid not in positives:
                    chosen = pid
                    break
            if chosen is not None:
                hard_negatives[qid] = chosen

    dual_model.train()
    return hard_negatives


# ---------------------------------------------------------------------------
# Hash-path helpers
# ---------------------------------------------------------------------------

def _mine_hard_negatives_hash(
    dual_model: DualEncoderRetriever,
    bundle: DatasetBundle,
    cfg: Dict,
    device: torch.device,
) -> Dict[str, str]:
    dual_model.eval()
    enc_cfg = cfg["model"]["encoder"]
    max_length = int(enc_cfg["max_length"])
    vocab_buckets = int(enc_cfg["vocab_buckets"])

    corpus_ids = list(bundle.corpus.keys())
    corpus_texts = [bundle.corpus[pid] for pid in corpus_ids]

    with torch.no_grad():
        doc_ids, doc_mask = collate_texts(corpus_texts, max_length, vocab_buckets, device)
        doc_emb = dual_model.encode_docs(doc_ids, doc_mask)

    hard_negatives: Dict[str, str] = {}
    with torch.no_grad():
        for qid, qtext in bundle.train_queries.items():
            q_ids, q_mask = collate_texts([qtext], max_length, vocab_buckets, device)
            q_emb = dual_model.encode_queries(q_ids, q_mask)
            scores = torch.matmul(doc_emb, q_emb.T).squeeze(-1)
            positives = bundle.train_query_to_positives.get(qid, set())
            ranked = torch.argsort(scores, descending=True).tolist()
            chosen = None
            for idx in ranked:
                pid = corpus_ids[idx]
                if pid not in positives:
                    chosen = pid
                    break
            if chosen is not None:
                hard_negatives[qid] = chosen

    dual_model.train()
    return hard_negatives


# ---------------------------------------------------------------------------
# Dual encoder training
# ---------------------------------------------------------------------------

def _train_dual_encoder(
    cfg: Dict,
    bundle: DatasetBundle,
    device: torch.device,
    checkpoint_dir: Path,
) -> TrainRunResult:
    train_cfg = cfg["model"]["training"]
    enc_cfg = cfg["model"]["encoder"]
    encoder_type = enc_cfg.get("type", "hash")
    seed = int(cfg["project"]["seed"])
    rng = random.Random(seed)

    model = _build_dual_encoder(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    batch_size = int(train_cfg["batch_size"])
    epochs = int(train_cfg["dual_epochs"])
    max_length = int(enc_cfg["max_length"])
    vocab_buckets = int(enc_cfg.get("vocab_buckets", 50000))

    last_loss = 0.0
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        for batch in _sample_batches(bundle.train_samples, batch_size, rng):
            q_texts = [s.query_text for s in batch]
            p_texts = [bundle.corpus[s.pos_pid] for s in batch]
            n_texts = [bundle.corpus[s.neg_pid] for s in batch]

            if encoder_type == "transformer":
                q_vec = model.encode_queries_from_text(q_texts, device)
                p_vec = model.encode_docs_from_text(p_texts, device)
                n_vec = model.encode_docs_from_text(n_texts, device)
            else:
                q_ids, q_mask = collate_texts(q_texts, max_length, vocab_buckets, device)
                p_ids, p_mask = collate_texts(p_texts, max_length, vocab_buckets, device)
                n_ids, n_mask = collate_texts(n_texts, max_length, vocab_buckets, device)
                q_vec = model.encode_queries(q_ids, q_mask)
                p_vec = model.encode_docs(p_ids, p_mask)
                n_vec = model.encode_docs(n_ids, n_mask)

            pos_scores = (q_vec * p_vec).sum(dim=-1)
            neg_scores = (q_vec * n_vec).sum(dim=-1)

            pair_loss = F.softplus(-(pos_scores - neg_scores)).mean()

            logits = torch.matmul(q_vec, p_vec.T) * 10.0
            labels = torch.arange(logits.size(0), device=device)
            inbatch_loss = F.cross_entropy(logits, labels)

            loss = pair_loss + inbatch_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())
            epoch_loss += last_loss
            n_batches += 1

        logger.info("Dual encoder epoch %d/%d  avg_loss=%.4f", epoch + 1, epochs, epoch_loss / max(n_batches, 1))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / "dual_encoder_baseline.pt"

    save_payload = {
        "experiment": "dual_encoder_baseline",
        "encoder_config": enc_cfg,
        "encoder_type": encoder_type,
        "state_dict": model.state_dict(),
    }

    # For transformer encoder, also save the model name for reconstruction
    if encoder_type == "transformer":
        save_payload["transformer_model"] = enc_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")

    torch.save(save_payload, ckpt_path)

    return TrainRunResult(
        experiment="dual_encoder_baseline",
        checkpoint_path=str(ckpt_path),
        final_loss=last_loss,
        notes={"epochs": epochs, "encoder_type": encoder_type},
    )


# ---------------------------------------------------------------------------
# Temperature calibration
# ---------------------------------------------------------------------------

def _fit_temperature(
    reranker: LateInteractionReranker,
    cfg: Dict,
    bundle: DatasetBundle,
    device: torch.device,
) -> None:
    if not reranker.calibration_enabled:
        return

    enc_cfg = cfg["model"]["encoder"]
    encoder_type = enc_cfg.get("type", "hash")
    max_length = int(enc_cfg["max_length"])
    vocab_buckets = int(enc_cfg.get("vocab_buckets", 50000))

    temp_opt = torch.optim.LBFGS([reranker.log_temperature], lr=0.1, max_iter=25)

    calibration_rows = []
    rng = random.Random(int(cfg["project"]["seed"]) + 100)
    for qid, qtext in list(bundle.dev_queries.items())[: min(512, len(bundle.dev_queries))]:
        positives = list(bundle.dev_qrels.get(qid, set()))
        if not positives:
            continue
        pos_pid = positives[0]
        neg_candidates = [pid for pid in bundle.corpus.keys() if pid not in bundle.dev_qrels.get(qid, set())]
        if not neg_candidates:
            continue
        neg_pid = rng.choice(neg_candidates)
        calibration_rows.append((qtext, bundle.corpus[pos_pid], 1.0))
        calibration_rows.append((qtext, bundle.corpus[neg_pid], 0.0))

    if not calibration_rows:
        return

    reranker.eval()

    if encoder_type == "transformer":
        q_texts = [r[0] for r in calibration_rows]
        d_texts = [r[1] for r in calibration_rows]
        labels = torch.tensor([r[2] for r in calibration_rows], dtype=torch.float32, device=device)
        with torch.no_grad():
            logits = reranker.raw_score_from_text(q_texts, d_texts, device).detach()
    else:
        q_ids, q_mask = collate_texts([r[0] for r in calibration_rows], max_length, vocab_buckets, device)
        d_ids, d_mask = collate_texts([r[1] for r in calibration_rows], max_length, vocab_buckets, device)
        labels = torch.tensor([r[2] for r in calibration_rows], dtype=torch.float32, device=device)
        with torch.no_grad():
            logits = reranker.raw_score(q_ids, q_mask, d_ids, d_mask).detach()

    def closure():
        temp_opt.zero_grad(set_to_none=True)
        probs = torch.sigmoid(logits / reranker.temperature())
        loss = F.binary_cross_entropy(probs, labels)
        loss.backward()
        return loss

    temp_opt.step(closure)


# ---------------------------------------------------------------------------
# Reranker training
# ---------------------------------------------------------------------------

def _train_reranker_experiment(
    experiment: str,
    dual_base: DualEncoderRetriever,
    cfg: Dict,
    bundle: DatasetBundle,
    device: torch.device,
    checkpoint_dir: Path,
    head: str,
    use_curriculum: bool,
    use_calibration: bool,
) -> TrainRunResult:
    seed = int(cfg["project"]["seed"])
    rng = random.Random(seed + hash(experiment) % 1000)
    train_cfg = cfg["model"]["training"]
    enc_cfg = cfg["model"]["encoder"]
    encoder_type = enc_cfg.get("type", "hash")
    cal_cfg = cfg["model"]["calibration"]
    curr_cfg = cfg["model"]["curriculum"]

    dual = copy.deepcopy(dual_base).to(device)
    reranker = LateInteractionReranker(
        dual_encoder=dual,
        head=head,
        calibration_enabled=use_calibration,
    ).to(device)

    optimizer = torch.optim.AdamW(
        reranker.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    batch_size = int(train_cfg["batch_size"])
    max_length = int(enc_cfg["max_length"])
    vocab_buckets = int(enc_cfg.get("vocab_buckets", 50000))
    cal_weight = float(cal_cfg["weight"])

    if use_curriculum:
        stages = curr_cfg["stages"]
    else:
        stages = [{"name": "no_curriculum", "epochs": int(train_cfg["reranker_epochs"]), "hard_negative_fraction": 0.0}]

    reranker.train()
    last_loss = 0.0

    # Mine hard negatives
    if encoder_type == "transformer":
        hard_negatives = _mine_hard_negatives_transformer(dual, bundle, device, batch_size)
    else:
        hard_negatives = _mine_hard_negatives_hash(dual, bundle, cfg, device)

    for stage in stages:
        hard_fraction = float(stage["hard_negative_fraction"])
        epochs = int(stage["epochs"])
        stage_negatives = _query_negatives_for_stage(bundle, hard_negatives, hard_fraction, rng)

        stage_samples: List[TrainSample] = []
        for base_sample in bundle.train_samples:
            neg_pid = stage_negatives.get(base_sample.qid, base_sample.neg_pid)
            if neg_pid not in bundle.corpus:
                continue
            stage_samples.append(
                TrainSample(
                    qid=base_sample.qid,
                    query_text=base_sample.query_text,
                    pos_pid=base_sample.pos_pid,
                    neg_pid=neg_pid,
                )
            )

        for ep in range(epochs):
            epoch_loss = 0.0
            n_batches = 0
            for batch in _sample_batches(stage_samples, batch_size, rng):
                q_texts = [s.query_text for s in batch]
                p_texts = [bundle.corpus[s.pos_pid] for s in batch]
                n_texts = [bundle.corpus[s.neg_pid] for s in batch]

                if encoder_type == "transformer":
                    pos_scores = reranker.raw_score_from_text(q_texts, p_texts, device)
                    neg_scores = reranker.raw_score_from_text(q_texts, n_texts, device)
                    q_vec = dual.encode_queries_from_text(q_texts, device)
                    p_vec = dual.encode_docs_from_text(p_texts, device)
                else:
                    q_ids, q_mask = collate_texts(q_texts, max_length, vocab_buckets, device)
                    p_ids, p_mask = collate_texts(p_texts, max_length, vocab_buckets, device)
                    n_ids, n_mask = collate_texts(n_texts, max_length, vocab_buckets, device)
                    pos_scores = reranker.raw_score(q_ids, q_mask, p_ids, p_mask)
                    neg_scores = reranker.raw_score(q_ids, q_mask, n_ids, n_mask)
                    q_vec = dual.encode_queries(q_ids, q_mask)
                    p_vec = dual.encode_docs(p_ids, p_mask)

                rank_loss = F.softplus(-(pos_scores - neg_scores)).mean()
                inbatch_logits = torch.matmul(q_vec, p_vec.T) * 10.0
                inbatch_labels = torch.arange(inbatch_logits.size(0), device=device)
                inbatch_loss = F.cross_entropy(inbatch_logits, inbatch_labels)

                loss = rank_loss + 0.25 * inbatch_loss

                if use_calibration and bool(cal_cfg.get("enabled", True)):
                    probs = torch.sigmoid(
                        torch.cat([pos_scores, neg_scores], dim=0) / reranker.temperature()
                    )
                    cal_labels = torch.cat(
                        [torch.ones_like(pos_scores), torch.zeros_like(neg_scores)],
                        dim=0,
                    )
                    cal_loss = F.binary_cross_entropy(probs, cal_labels)
                    loss = loss + cal_weight * cal_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                last_loss = float(loss.item())
                epoch_loss += last_loss
                n_batches += 1

            logger.info(
                "[%s] stage=%s epoch=%d/%d avg_loss=%.4f",
                experiment, stage["name"], ep + 1, epochs,
                epoch_loss / max(n_batches, 1),
            )

    if use_calibration and bool(cal_cfg.get("enabled", True)):
        _fit_temperature(reranker, cfg, bundle, device)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{experiment}.pt"

    save_payload = {
        "experiment": experiment,
        "encoder_config": enc_cfg,
        "encoder_type": encoder_type,
        "reranker_head": head,
        "calibration_enabled": use_calibration,
        "dual_state_dict": dual.state_dict(),
        "reranker_state_dict": reranker.state_dict(),
    }
    if encoder_type == "transformer":
        save_payload["transformer_model"] = enc_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")

    torch.save(save_payload, ckpt_path)

    return TrainRunResult(
        experiment=experiment,
        checkpoint_path=str(ckpt_path),
        final_loss=last_loss,
        notes={
            "head": head,
            "use_curriculum": use_curriculum,
            "use_calibration": use_calibration,
            "encoder_type": encoder_type,
        },
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def train_experiments(cfg: Dict, bundle: DatasetBundle) -> Dict:
    experiments = cfg["experiments"]["run"]
    artifacts_dir = Path(cfg["project"]["artifacts_dir"])
    ckpt_dir = artifacts_dir / "checkpoints"
    device = resolve_device(cfg["model"]["training"]["device"])

    train_results: List[TrainRunResult] = []

    need_dual = any(
        exp in experiments
        for exp in [
            "dual_encoder_baseline",
            "caldera_full",
            "ablation_no_curriculum",
            "ablation_cls_dot",
            "ablation_no_calibration",
        ]
    )

    dual_result = None
    dual_model = None
    if need_dual:
        dual_result = _train_dual_encoder(cfg, bundle, device, ckpt_dir)
        train_results.append(dual_result)

        dual_model = _build_dual_encoder(cfg).to(device)
        payload = torch.load(dual_result.checkpoint_path, map_location=device, weights_only=False)
        dual_model.load_state_dict(payload["state_dict"])

    if dual_model is not None:
        if "caldera_full" in experiments:
            train_results.append(
                _train_reranker_experiment(
                    experiment="caldera_full",
                    dual_base=dual_model,
                    cfg=cfg,
                    bundle=bundle,
                    device=device,
                    checkpoint_dir=ckpt_dir,
                    head="maxsim",
                    use_curriculum=True,
                    use_calibration=True,
                )
            )

        if "ablation_no_curriculum" in experiments:
            train_results.append(
                _train_reranker_experiment(
                    experiment="ablation_no_curriculum",
                    dual_base=dual_model,
                    cfg=cfg,
                    bundle=bundle,
                    device=device,
                    checkpoint_dir=ckpt_dir,
                    head="maxsim",
                    use_curriculum=False,
                    use_calibration=True,
                )
            )

        if "ablation_cls_dot" in experiments:
            train_results.append(
                _train_reranker_experiment(
                    experiment="ablation_cls_dot",
                    dual_base=dual_model,
                    cfg=cfg,
                    bundle=bundle,
                    device=device,
                    checkpoint_dir=ckpt_dir,
                    head="cls_dot",
                    use_curriculum=True,
                    use_calibration=True,
                )
            )

        if "ablation_no_calibration" in experiments:
            train_results.append(
                _train_reranker_experiment(
                    experiment="ablation_no_calibration",
                    dual_base=dual_model,
                    cfg=cfg,
                    bundle=bundle,
                    device=device,
                    checkpoint_dir=ckpt_dir,
                    head="maxsim",
                    use_curriculum=True,
                    use_calibration=False,
                )
            )

    summary = {
        "generated_at_utc": utc_now_iso(),
        "device": str(device),
        "runs": [asdict(x) for x in train_results],
    }
    write_json(summary, artifacts_dir / "training_summary.json")
    return summary


def load_dual_from_checkpoint(path: str | Path, device: torch.device) -> DualEncoderRetriever:
    payload = torch.load(path, map_location=device, weights_only=False)
    enc_cfg = payload["encoder_config"]
    encoder_type = payload.get("encoder_type", enc_cfg.get("type", "hash"))

    if encoder_type == "transformer":
        model = DualEncoderRetriever(
            embedding_dim=int(enc_cfg["embedding_dim"]),
            dropout=float(enc_cfg["dropout"]),
            encoder_type="transformer",
            transformer_model=payload.get("transformer_model", enc_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")),
            max_length=int(enc_cfg["max_length"]),
        ).to(device)
    else:
        model = DualEncoderRetriever(
            vocab_buckets=int(enc_cfg["vocab_buckets"]),
            embedding_dim=int(enc_cfg["embedding_dim"]),
            dropout=float(enc_cfg["dropout"]),
            encoder_type="hash",
        ).to(device)

    state = payload.get("state_dict") or payload.get("dual_state_dict")
    if state is None:
        raise ValueError(f"Checkpoint missing dual encoder state: {path}")
    model.load_state_dict(state)
    model.eval()
    return model


def load_reranker_from_checkpoint(path: str | Path, device: torch.device) -> LateInteractionReranker:
    payload = torch.load(path, map_location=device, weights_only=False)
    enc_cfg = payload["encoder_config"]
    encoder_type = payload.get("encoder_type", enc_cfg.get("type", "hash"))

    if encoder_type == "transformer":
        dual = DualEncoderRetriever(
            embedding_dim=int(enc_cfg["embedding_dim"]),
            dropout=float(enc_cfg["dropout"]),
            encoder_type="transformer",
            transformer_model=payload.get("transformer_model", enc_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")),
            max_length=int(enc_cfg["max_length"]),
        ).to(device)
    else:
        dual = DualEncoderRetriever(
            vocab_buckets=int(enc_cfg["vocab_buckets"]),
            embedding_dim=int(enc_cfg["embedding_dim"]),
            dropout=float(enc_cfg["dropout"]),
            encoder_type="hash",
        ).to(device)

    dual.load_state_dict(payload["dual_state_dict"])

    reranker = LateInteractionReranker(
        dual_encoder=dual,
        head=str(payload.get("reranker_head", "maxsim")),
        calibration_enabled=bool(payload.get("calibration_enabled", True)),
    ).to(device)
    reranker.load_state_dict(payload["reranker_state_dict"])
    reranker.eval()
    return reranker
