from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def mrr_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    for rank, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for i, pid in enumerate(ranked[:k], start=1):
        rel = 1.0 if pid in relevant else 0.0
        dcg += rel / np.log2(i + 1)

    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0

    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
    return float(dcg / idcg)


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for pid in ranked[:k] if pid in relevant)
    return float(hits / len(relevant))


def summarize_ranking_metrics(
    rankings: Dict[str, List[str]],
    qrels: Dict[str, set[str]],
    top_k: int,
    recall_k: int,
) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    qids = sorted(set(rankings.keys()) & set(qrels.keys()))

    mrr_scores: List[float] = []
    ndcg_scores: List[float] = []
    recall_scores: List[float] = []

    for qid in qids:
        ranked = rankings[qid]
        rel = qrels[qid]
        mrr_scores.append(mrr_at_k(ranked, rel, top_k))
        ndcg_scores.append(ndcg_at_k(ranked, rel, top_k))
        recall_scores.append(recall_at_k(ranked, rel, recall_k))

    metrics = {
        "MRR@10": float(np.mean(mrr_scores) if mrr_scores else 0.0),
        "nDCG@10": float(np.mean(ndcg_scores) if ndcg_scores else 0.0),
        "Recall@100": float(np.mean(recall_scores) if recall_scores else 0.0),
    }
    per_query = {
        "mrr": mrr_scores,
        "ndcg": ndcg_scores,
        "recall": recall_scores,
    }
    return metrics, per_query


def calibration_metrics(prob_label_pairs: Iterable[Tuple[float, float]], bins: int) -> Dict[str, float]:
    pairs = list(prob_label_pairs)
    if not pairs:
        return {"ECE": 0.0, "Brier": 0.0}

    probs = np.array([p for p, _ in pairs], dtype=np.float64)
    labels = np.array([y for _, y in pairs], dtype=np.float64)

    brier = float(np.mean((probs - labels) ** 2))

    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs < hi if i < bins - 1 else probs <= hi)
        if not np.any(mask):
            continue
        acc = np.mean(labels[mask])
        conf = np.mean(probs[mask])
        ece += np.abs(acc - conf) * np.mean(mask)

    return {
        "ECE": float(ece),
        "Brier": brier,
    }


def paired_bootstrap_test(
    model_a: Sequence[float],
    model_b: Sequence[float],
    n_samples: int,
    seed: int,
) -> Dict[str, float | List[float]]:
    arr_a = np.asarray(model_a, dtype=np.float64)
    arr_b = np.asarray(model_b, dtype=np.float64)
    n = min(len(arr_a), len(arr_b))
    if n == 0:
        return {
            "observed_delta": 0.0,
            "p_value": 1.0,
            "ci95": [0.0, 0.0],
        }

    arr_a = arr_a[:n]
    arr_b = arr_b[:n]

    observed = float(np.mean(arr_a - arr_b))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_samples):
        idx = rng.integers(0, n, size=n)
        deltas.append(float(np.mean(arr_a[idx] - arr_b[idx])))

    deltas_arr = np.asarray(deltas, dtype=np.float64)
    p_low = np.mean(deltas_arr <= 0.0)
    p_high = np.mean(deltas_arr >= 0.0)
    p_value = float(2 * min(p_low, p_high))

    return {
        "observed_delta": observed,
        "p_value": min(1.0, p_value),
        "ci95": [
            float(np.percentile(deltas_arr, 2.5)),
            float(np.percentile(deltas_arr, 97.5)),
        ],
    }
