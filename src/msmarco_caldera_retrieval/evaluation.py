"""Evaluation pipeline for CALDERA retrieval experiments.

Supports both hash-based and transformer-based encoders. Each experiment
is evaluated on dev and OOD splits, producing ranking metrics (MRR@10,
nDCG@10, Recall@100), calibration metrics (ECE, Brier), efficiency
metrics (p95 latency, QPS, GPU memory), and paired bootstrap tests.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from rank_bm25 import BM25Okapi

from msmarco_caldera_retrieval.data.datasets import DatasetBundle
from msmarco_caldera_retrieval.metrics import (
    calibration_metrics,
    paired_bootstrap_test,
    summarize_ranking_metrics,
)
from msmarco_caldera_retrieval.models.retrievers import DualEncoderRetriever, LateInteractionReranker
from msmarco_caldera_retrieval.models.text import collate_texts
from msmarco_caldera_retrieval.training import (
    load_dual_from_checkpoint,
    load_reranker_from_checkpoint,
    resolve_device,
)
from msmarco_caldera_retrieval.utils.io_utils import utc_now_iso, write_json

logger = logging.getLogger(__name__)


def _prob_from_score(score: float, temperature: float = 1.0) -> float:
    return float(1.0 / (1.0 + np.exp(-(score / max(temperature, 1e-6)))))


# ---------------------------------------------------------------------------
# BM25 baseline
# ---------------------------------------------------------------------------

def _bm25_rank(
    corpus: Dict[str, str],
    queries: Dict[str, str],
    top_k: int,
) -> Tuple[Dict[str, List[str]], Dict[str, List[Tuple[str, float]]], List[float], float]:
    pids = list(corpus.keys())
    tokenized_docs = [corpus[pid].lower().split() for pid in pids]
    bm25 = BM25Okapi(tokenized_docs)

    rankings: Dict[str, List[str]] = {}
    scored_rankings: Dict[str, List[Tuple[str, float]]] = {}
    latencies_ms: List[float] = []

    t0 = time.perf_counter()
    for qid, qtext in queries.items():
        start = time.perf_counter()
        scores = bm25.get_scores(qtext.lower().split())
        order = np.argsort(scores)[::-1][:top_k]
        ranked = [pids[i] for i in order]
        scored = [(pids[i], float(scores[i])) for i in order]
        rankings[qid] = ranked
        scored_rankings[qid] = scored
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    total_s = time.perf_counter() - t0
    qps = float(len(queries) / max(total_s, 1e-9))
    return rankings, scored_rankings, latencies_ms, qps


# ---------------------------------------------------------------------------
# Hash-encoder dual ranking
# ---------------------------------------------------------------------------

def _encode_corpus_dual_hash(
    model: DualEncoderRetriever,
    corpus: Dict[str, str],
    device: torch.device,
    max_length: int,
    vocab_buckets: int,
    batch_size: int,
) -> Tuple[List[str], torch.Tensor]:
    pids = list(corpus.keys())
    texts = [corpus[pid] for pid in pids]
    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            d_ids, d_mask = collate_texts(batch_texts, max_length, vocab_buckets, device)
            emb = model.encode_docs(d_ids, d_mask)
            chunks.append(emb)
    matrix = torch.cat(chunks, dim=0) if chunks else torch.empty((0, 1), device=device)
    return pids, matrix


def _dual_rank_hash(
    model: DualEncoderRetriever,
    corpus: Dict[str, str],
    queries: Dict[str, str],
    device: torch.device,
    top_k: int,
    max_length: int,
    vocab_buckets: int,
    batch_size: int,
) -> Tuple[Dict[str, List[str]], Dict[str, List[Tuple[str, float]]], List[float], float]:
    pids, matrix = _encode_corpus_dual_hash(model, corpus, device, max_length, vocab_buckets, batch_size)

    rankings: Dict[str, List[str]] = {}
    scored_rankings: Dict[str, List[Tuple[str, float]]] = {}
    latencies_ms: List[float] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for qid, qtext in queries.items():
            start = time.perf_counter()
            q_ids, q_mask = collate_texts([qtext], max_length, vocab_buckets, device)
            q_emb = model.encode_queries(q_ids, q_mask).squeeze(0)
            scores = torch.matmul(matrix, q_emb)
            vals, idx = torch.topk(scores, k=min(top_k, scores.size(0)))
            ranked = [pids[i] for i in idx.tolist()]
            scored = [(pids[i], float(s)) for i, s in zip(idx.tolist(), vals.tolist())]
            rankings[qid] = ranked
            scored_rankings[qid] = scored
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    total_s = time.perf_counter() - t0
    qps = float(len(queries) / max(total_s, 1e-9))
    return rankings, scored_rankings, latencies_ms, qps


# ---------------------------------------------------------------------------
# Transformer dual ranking
# ---------------------------------------------------------------------------

def _encode_corpus_dual_transformer(
    model: DualEncoderRetriever,
    corpus: Dict[str, str],
    device: torch.device,
    batch_size: int,
) -> Tuple[List[str], torch.Tensor]:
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


def _dual_rank_transformer(
    model: DualEncoderRetriever,
    corpus: Dict[str, str],
    queries: Dict[str, str],
    device: torch.device,
    top_k: int,
    batch_size: int,
) -> Tuple[Dict[str, List[str]], Dict[str, List[Tuple[str, float]]], List[float], float]:
    pids, matrix = _encode_corpus_dual_transformer(model, corpus, device, batch_size)

    rankings: Dict[str, List[str]] = {}
    scored_rankings: Dict[str, List[Tuple[str, float]]] = {}
    latencies_ms: List[float] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for qid, qtext in queries.items():
            start = time.perf_counter()
            q_emb = model.encode_queries_from_text([qtext], device).squeeze(0)
            scores = torch.matmul(matrix, q_emb)
            vals, idx = torch.topk(scores, k=min(top_k, scores.size(0)))
            ranked = [pids[i] for i in idx.tolist()]
            scored = [(pids[i], float(s)) for i, s in zip(idx.tolist(), vals.tolist())]
            rankings[qid] = ranked
            scored_rankings[qid] = scored
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    total_s = time.perf_counter() - t0
    qps = float(len(queries) / max(total_s, 1e-9))
    return rankings, scored_rankings, latencies_ms, qps


# ---------------------------------------------------------------------------
# CALDERA reranking
# ---------------------------------------------------------------------------

def _caldera_rank_hash(
    dual_model: DualEncoderRetriever,
    reranker: LateInteractionReranker,
    corpus: Dict[str, str],
    queries: Dict[str, str],
    device: torch.device,
    candidate_k: int,
    rerank_k: int,
    output_top_k: int,
    max_length: int,
    vocab_buckets: int,
    batch_size: int,
) -> Tuple[Dict[str, List[str]], Dict[str, List[Tuple[str, float]]], List[float], float]:
    pids, matrix = _encode_corpus_dual_hash(dual_model, corpus, device, max_length, vocab_buckets, batch_size)

    rankings: Dict[str, List[str]] = {}
    scored_rankings: Dict[str, List[Tuple[str, float]]] = {}
    latencies_ms: List[float] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for qid, qtext in queries.items():
            start = time.perf_counter()
            q_ids, q_mask = collate_texts([qtext], max_length, vocab_buckets, device)
            q_emb = dual_model.encode_queries(q_ids, q_mask).squeeze(0)
            cand_scores = torch.matmul(matrix, q_emb)

            c_vals, c_idx = torch.topk(cand_scores, k=min(candidate_k, cand_scores.size(0)))
            candidate_ids = [pids[i] for i in c_idx.tolist()]
            candidate_texts = [corpus[pid] for pid in candidate_ids]

            doc_ids, doc_mask = collate_texts(candidate_texts, max_length, vocab_buckets, device)
            q_ids_rep, q_mask_rep = collate_texts([qtext] * len(candidate_texts), max_length, vocab_buckets, device)
            rerank_scores = reranker.raw_score(q_ids_rep, q_mask_rep, doc_ids, doc_mask)

            topn = min(rerank_k, rerank_scores.size(0))
            rr_vals, rr_idx = torch.topk(rerank_scores, k=topn)
            reranked_ids = [candidate_ids[i] for i in rr_idx.tolist()]
            reranked_scores = [float(v) for v in rr_vals.tolist()]

            final_ids = reranked_ids[:output_top_k]
            final_scores = reranked_scores[:output_top_k]
            rankings[qid] = final_ids
            scored_rankings[qid] = list(zip(final_ids, final_scores))
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    total_s = time.perf_counter() - t0
    qps = float(len(queries) / max(total_s, 1e-9))
    return rankings, scored_rankings, latencies_ms, qps


def _caldera_rank_transformer(
    dual_model: DualEncoderRetriever,
    reranker: LateInteractionReranker,
    corpus: Dict[str, str],
    queries: Dict[str, str],
    device: torch.device,
    candidate_k: int,
    rerank_k: int,
    output_top_k: int,
    batch_size: int,
) -> Tuple[Dict[str, List[str]], Dict[str, List[Tuple[str, float]]], List[float], float]:
    pids, matrix = _encode_corpus_dual_transformer(dual_model, corpus, device, batch_size)

    rankings: Dict[str, List[str]] = {}
    scored_rankings: Dict[str, List[Tuple[str, float]]] = {}
    latencies_ms: List[float] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for qid, qtext in queries.items():
            start = time.perf_counter()
            q_emb = dual_model.encode_queries_from_text([qtext], device).squeeze(0)
            cand_scores = torch.matmul(matrix, q_emb)

            c_vals, c_idx = torch.topk(cand_scores, k=min(candidate_k, cand_scores.size(0)))
            candidate_ids = [pids[i] for i in c_idx.tolist()]
            candidate_texts = [corpus[pid] for pid in candidate_ids]

            # Rerank in sub-batches to avoid OOM
            all_rerank_scores = []
            for rb_start in range(0, len(candidate_texts), batch_size):
                rb_end = min(rb_start + batch_size, len(candidate_texts))
                rb_q = [qtext] * (rb_end - rb_start)
                rb_d = candidate_texts[rb_start:rb_end]
                scores = reranker.raw_score_from_text(rb_q, rb_d, device)
                all_rerank_scores.append(scores)

            rerank_scores = torch.cat(all_rerank_scores, dim=0)

            topn = min(rerank_k, rerank_scores.size(0))
            rr_vals, rr_idx = torch.topk(rerank_scores, k=topn)
            reranked_ids = [candidate_ids[i] for i in rr_idx.tolist()]
            reranked_scores = [float(v) for v in rr_vals.tolist()]

            final_ids = reranked_ids[:output_top_k]
            final_scores = reranked_scores[:output_top_k]
            rankings[qid] = final_ids
            scored_rankings[qid] = list(zip(final_ids, final_scores))
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    total_s = time.perf_counter() - t0
    qps = float(len(queries) / max(total_s, 1e-9))
    return rankings, scored_rankings, latencies_ms, qps


# ---------------------------------------------------------------------------
# Shared evaluation helpers
# ---------------------------------------------------------------------------

def _evaluate_split(
    rankings: Dict[str, List[str]],
    scored_rankings: Dict[str, List[Tuple[str, float]]],
    qrels: Dict[str, set[str]],
    top_k: int,
    recall_k: int,
    ece_bins: int,
    temperature: float,
) -> Tuple[Dict[str, float], Dict[str, List[float]], Dict[str, float]]:
    metrics, per_query = summarize_ranking_metrics(rankings, qrels, top_k, recall_k)

    prob_pairs = []
    for qid, scored in scored_rankings.items():
        rel = qrels.get(qid, set())
        for pid, score in scored[:top_k]:
            prob_pairs.append((_prob_from_score(score, temperature), 1.0 if pid in rel else 0.0))

    cal = calibration_metrics(prob_pairs, bins=ece_bins)
    return metrics, per_query, cal


def _efficiency(latencies_ms: Sequence[float], qps: float) -> Dict[str, float]:
    if latencies_ms:
        p95 = float(np.percentile(np.asarray(latencies_ms, dtype=np.float64), 95))
    else:
        p95 = 0.0

    if torch.cuda.is_available():
        gpu_mem_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        torch.cuda.reset_peak_memory_stats()
    else:
        gpu_mem_mb = 0.0

    return {
        "p95_latency_ms": p95,
        "qps": float(qps),
        "gpu_memory_mb": gpu_mem_mb,
    }


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------

def evaluate_all(cfg: Dict, bundle: DatasetBundle) -> Dict:
    device = resolve_device(cfg["model"]["training"]["device"])
    train_cfg = cfg["model"]["training"]
    eval_cfg = cfg["evaluation"]
    enc_cfg = cfg["model"]["encoder"]
    encoder_type = enc_cfg.get("type", "hash")
    artifacts_dir = Path(cfg["project"]["artifacts_dir"])
    ckpt_dir = artifacts_dir / "checkpoints"

    top_k = int(eval_cfg["top_k"])
    recall_k = int(eval_cfg["recall_k"])
    ece_bins = int(eval_cfg["ece_bins"])
    batch_size = int(train_cfg["batch_size"])
    max_length = int(enc_cfg["max_length"])
    vocab_buckets = int(enc_cfg.get("vocab_buckets", 50000))
    candidate_k = int(train_cfg["candidate_k"])
    rerank_k = int(train_cfg["rerank_k"])

    experiments = cfg["experiments"]["run"]
    results: Dict[str, Dict] = {}

    # --- BM25 ---
    if "bm25" in experiments:
        logger.info("Evaluating BM25 ...")
        dev_rank, dev_scored, dev_lat, dev_qps = _bm25_rank(bundle.corpus, bundle.dev_queries, top_k=recall_k)
        dev_metrics, dev_per_query, dev_cal = _evaluate_split(
            dev_rank, dev_scored, bundle.dev_qrels, top_k, recall_k, ece_bins, temperature=1.0,
        )

        ood_rank, ood_scored, ood_lat, ood_qps = _bm25_rank(bundle.ood_corpus, bundle.ood_queries, top_k=recall_k)
        ood_metrics, _, _ = _evaluate_split(
            ood_rank, ood_scored, bundle.ood_qrels, top_k, recall_k, ece_bins, temperature=1.0,
        )

        results["bm25"] = {
            "dev": dev_metrics,
            "ood": {"nDCG@10": ood_metrics["nDCG@10"], "Recall@100": ood_metrics["Recall@100"]},
            "calibration": dev_cal,
            "efficiency": _efficiency(dev_lat + ood_lat, (dev_qps + ood_qps) / 2.0),
            "_per_query_dev": dev_per_query,
        }

    # --- Dual encoder baseline ---
    dual_ckpt = ckpt_dir / "dual_encoder_baseline.pt"
    if dual_ckpt.exists() and "dual_encoder_baseline" in experiments:
        logger.info("Evaluating dual encoder baseline ...")
        dual = load_dual_from_checkpoint(dual_ckpt, device)

        if encoder_type == "transformer":
            dev_rank, dev_scored, dev_lat, dev_qps = _dual_rank_transformer(
                dual, bundle.corpus, bundle.dev_queries, device, top_k=recall_k, batch_size=batch_size,
            )
        else:
            dev_rank, dev_scored, dev_lat, dev_qps = _dual_rank_hash(
                dual, bundle.corpus, bundle.dev_queries, device,
                top_k=recall_k, max_length=max_length, vocab_buckets=vocab_buckets, batch_size=batch_size,
            )

        dev_metrics, dev_per_query, dev_cal = _evaluate_split(
            dev_rank, dev_scored, bundle.dev_qrels, top_k, recall_k, ece_bins, temperature=1.0,
        )

        if encoder_type == "transformer":
            ood_rank, ood_scored, ood_lat, ood_qps = _dual_rank_transformer(
                dual, bundle.ood_corpus, bundle.ood_queries, device, top_k=recall_k, batch_size=batch_size,
            )
        else:
            ood_rank, ood_scored, ood_lat, ood_qps = _dual_rank_hash(
                dual, bundle.ood_corpus, bundle.ood_queries, device,
                top_k=recall_k, max_length=max_length, vocab_buckets=vocab_buckets, batch_size=batch_size,
            )

        ood_metrics, _, _ = _evaluate_split(
            ood_rank, ood_scored, bundle.ood_qrels, top_k, recall_k, ece_bins, temperature=1.0,
        )

        results["dual_encoder_baseline"] = {
            "dev": dev_metrics,
            "ood": {"nDCG@10": ood_metrics["nDCG@10"], "Recall@100": ood_metrics["Recall@100"]},
            "calibration": dev_cal,
            "efficiency": _efficiency(dev_lat + ood_lat, (dev_qps + ood_qps) / 2.0),
            "_per_query_dev": dev_per_query,
        }

    # --- Reranker experiments ---
    reranker_exps = [
        "caldera_full",
        "ablation_no_curriculum",
        "ablation_cls_dot",
        "ablation_no_calibration",
    ]
    for exp in reranker_exps:
        if exp not in experiments:
            continue
        ckpt = ckpt_dir / f"{exp}.pt"
        if not ckpt.exists():
            continue

        logger.info("Evaluating %s ...", exp)
        reranker = load_reranker_from_checkpoint(ckpt, device)
        dual = reranker.dual_encoder
        temp = float(reranker.temperature().detach().cpu().item()) if reranker.calibration_enabled else 1.0

        if encoder_type == "transformer":
            dev_rank, dev_scored, dev_lat, dev_qps = _caldera_rank_transformer(
                dual_model=dual, reranker=reranker, corpus=bundle.corpus, queries=bundle.dev_queries,
                device=device, candidate_k=candidate_k, rerank_k=rerank_k, output_top_k=recall_k,
                batch_size=batch_size,
            )
        else:
            dev_rank, dev_scored, dev_lat, dev_qps = _caldera_rank_hash(
                dual_model=dual, reranker=reranker, corpus=bundle.corpus, queries=bundle.dev_queries,
                device=device, candidate_k=candidate_k, rerank_k=rerank_k, output_top_k=recall_k,
                max_length=max_length, vocab_buckets=vocab_buckets, batch_size=batch_size,
            )

        dev_metrics, dev_per_query, dev_cal = _evaluate_split(
            dev_rank, dev_scored, bundle.dev_qrels, top_k, recall_k, ece_bins, temperature=temp,
        )

        if encoder_type == "transformer":
            ood_rank, ood_scored, ood_lat, ood_qps = _caldera_rank_transformer(
                dual_model=dual, reranker=reranker, corpus=bundle.ood_corpus, queries=bundle.ood_queries,
                device=device, candidate_k=candidate_k, rerank_k=rerank_k, output_top_k=recall_k,
                batch_size=batch_size,
            )
        else:
            ood_rank, ood_scored, ood_lat, ood_qps = _caldera_rank_hash(
                dual_model=dual, reranker=reranker, corpus=bundle.ood_corpus, queries=bundle.ood_queries,
                device=device, candidate_k=candidate_k, rerank_k=rerank_k, output_top_k=recall_k,
                max_length=max_length, vocab_buckets=vocab_buckets, batch_size=batch_size,
            )

        ood_metrics, _, _ = _evaluate_split(
            ood_rank, ood_scored, bundle.ood_qrels, top_k, recall_k, ece_bins, temperature=temp,
        )

        results[exp] = {
            "dev": dev_metrics,
            "ood": {"nDCG@10": ood_metrics["nDCG@10"], "Recall@100": ood_metrics["Recall@100"]},
            "calibration": dev_cal,
            "efficiency": _efficiency(dev_lat + ood_lat, (dev_qps + ood_qps) / 2.0),
            "temperature": temp,
            "_per_query_dev": dev_per_query,
        }

    # --- Statistical tests ---
    tests = {}
    samples = int(eval_cfg["bootstrap_samples"])
    seed = int(cfg["project"]["seed"])

    for metric_key, per_query_key in [("MRR@10", "mrr"), ("nDCG@10", "ndcg")]:
        if "caldera_full" not in results:
            continue
        cal_arr = results["caldera_full"]["_per_query_dev"][per_query_key]

        for baseline in ["bm25", "dual_encoder_baseline"]:
            if baseline not in results:
                continue
            base_arr = results[baseline]["_per_query_dev"][per_query_key]
            tests[f"caldera_full_vs_{baseline}_{metric_key}"] = paired_bootstrap_test(
                model_a=cal_arr,
                model_b=base_arr,
                n_samples=samples,
                seed=seed,
            )

    public_results = {}
    for exp, payload in results.items():
        filtered = {k: v for k, v in payload.items() if not k.startswith("_")}
        public_results[exp] = filtered

    output = {
        "generated_at_utc": utc_now_iso(),
        "config_path": cfg["_meta"]["config_path"],
        "experiments": public_results,
        "statistical_tests": tests,
    }

    write_json(output, artifacts_dir / "results.json")
    return output
