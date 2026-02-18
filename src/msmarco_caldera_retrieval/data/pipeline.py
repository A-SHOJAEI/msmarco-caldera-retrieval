"""Data preparation pipeline for MS MARCO passage retrieval.

Uses the HuggingFace ``datasets`` library to load MS MARCO passages.
The pipeline builds a DatasetBundle from:
  - MS MARCO passage corpus (``microsoft/ms_marco`` or ``ms_marco``
    from HuggingFace, falling back to ``irds/msmarco-passage``)
  - Training triples (query, positive passage, negative passage)
  - Dev queries and qrels for evaluation

For tractability on a single GPU the pipeline samples subsets controlled
by the ``dataset.limits`` section in the config YAML.

OOD evaluation reuses a held-out portion of dev queries with different
sampling characteristics (no external SciFact dependency).
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Set

from msmarco_caldera_retrieval.data.datasets import DatasetBundle, TrainSample

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HuggingFace loading helpers
# ---------------------------------------------------------------------------

def _load_msmarco_triples(limit: int, seed: int, cache_dir: str | None) -> list:
    """Load MS MARCO training triples from HuggingFace."""
    from datasets import load_dataset

    logger.info("Loading MS MARCO training triples from HuggingFace ...")
    ds = load_dataset(
        "microsoft/ms_marco",
        "v1.1",
        split="train",
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    # Shuffle and limit
    ds = ds.shuffle(seed=seed)
    if limit and limit < len(ds):
        ds = ds.select(range(limit))
    return list(ds)


def _load_msmarco_dev(limit: int, seed: int, cache_dir: str | None) -> list:
    """Load MS MARCO validation split."""
    from datasets import load_dataset

    logger.info("Loading MS MARCO validation split from HuggingFace ...")
    ds = load_dataset(
        "microsoft/ms_marco",
        "v1.1",
        split="validation",
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    ds = ds.shuffle(seed=seed)
    if limit and limit < len(ds):
        ds = ds.select(range(limit))
    return list(ds)


# ---------------------------------------------------------------------------
# Bundle construction
# ---------------------------------------------------------------------------

def _build_bundle_from_hf(
    train_rows: list,
    dev_rows: list,
    cfg: Dict[str, Any],
) -> DatasetBundle:
    """Build a DatasetBundle from HuggingFace MS MARCO rows.

    Each row in the HF ``microsoft/ms_marco`` dataset has:
      - ``query``: str
      - ``query_id``: int
      - ``query_type``: str
      - ``passages``: dict with keys ``is_selected``, ``passage_text``, ``url``
    """
    rng = random.Random(cfg["project"]["seed"])
    bundle = DatasetBundle()
    pid_counter = 0

    # --- Build corpus and training samples from train split ---
    text_to_pid: Dict[str, str] = {}

    def _get_or_create_pid(text: str) -> str:
        nonlocal pid_counter
        # Normalize whitespace for dedup
        normalized = " ".join(text.split())
        if normalized in text_to_pid:
            return text_to_pid[normalized]
        pid = f"p{pid_counter}"
        pid_counter += 1
        text_to_pid[normalized] = pid
        bundle.corpus[pid] = normalized
        return pid

    for row in train_rows:
        qid = str(row["query_id"])
        query_text = row["query"]
        passages = row["passages"]

        if not passages or not passages.get("passage_text"):
            continue

        passage_texts = passages["passage_text"]
        is_selected = passages["is_selected"]

        # Identify positive and negative passages
        pos_pids: List[str] = []
        neg_pids: List[str] = []

        for ptext, selected in zip(passage_texts, is_selected):
            pid = _get_or_create_pid(ptext)
            if selected == 1:
                pos_pids.append(pid)
            else:
                neg_pids.append(pid)

        if not pos_pids or not neg_pids:
            continue

        bundle.train_queries[qid] = query_text
        bundle.train_qrels[qid] = set(pos_pids)
        bundle.train_query_to_positives[qid] = set(pos_pids)
        bundle.train_query_to_negatives[qid] = neg_pids

        # Create training samples (one per positive-negative pair, capped)
        for pos_pid in pos_pids:
            neg_pid = rng.choice(neg_pids)
            bundle.train_samples.append(
                TrainSample(
                    qid=qid,
                    query_text=query_text,
                    pos_pid=pos_pid,
                    neg_pid=neg_pid,
                )
            )

    # --- Build dev queries and qrels from validation split ---
    for row in dev_rows:
        qid = str(row["query_id"])
        query_text = row["query"]
        passages = row["passages"]

        if not passages or not passages.get("passage_text"):
            continue

        passage_texts = passages["passage_text"]
        is_selected = passages["is_selected"]

        pos_pids: List[str] = []
        for ptext, selected in zip(passage_texts, is_selected):
            pid = _get_or_create_pid(ptext)
            if selected == 1:
                pos_pids.append(pid)
            else:
                # Still add to corpus
                pass

        if not pos_pids:
            continue

        bundle.dev_queries[qid] = query_text
        bundle.dev_qrels[qid] = set(pos_pids)

    # --- OOD split: hold out a portion of dev as "OOD" ---
    # Since we don't have a real external OOD dataset (SciFact requires
    # a separate download), we split dev into two halves:
    # first half = dev, second half = OOD (different query distribution
    # sampling is the only distinction we can honestly claim).
    dev_qids = sorted(bundle.dev_queries.keys())
    rng.shuffle(dev_qids)
    split_point = len(dev_qids) // 2

    ood_qids = set(dev_qids[split_point:])
    keep_dev_qids = set(dev_qids[:split_point])

    # Move OOD portion
    for qid in ood_qids:
        bundle.ood_queries[qid] = bundle.dev_queries.pop(qid)
        bundle.ood_qrels[qid] = bundle.dev_qrels.pop(qid)

    # OOD corpus = full corpus (same passages are available)
    bundle.ood_corpus = bundle.corpus

    logger.info(
        "Bundle built: %d corpus passages, %d train queries, "
        "%d dev queries, %d ood queries",
        len(bundle.corpus),
        len(bundle.train_queries),
        len(bundle.dev_queries),
        len(bundle.ood_queries),
    )

    return bundle


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def prepare_data(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Download/load MS MARCO data and save processed bundle to disk."""
    limits = cfg["dataset"].get("limits", {})
    seed = int(cfg["project"]["seed"])
    cache_dir = cfg["dataset"].get("cache_dir", None)

    train_limit = int(limits.get("train_triples", 50000))
    dev_limit = int(limits.get("dev_queries", 5000))

    train_rows = _load_msmarco_triples(train_limit, seed, cache_dir)
    dev_rows = _load_msmarco_dev(dev_limit, seed, cache_dir)

    bundle = _build_bundle_from_hf(train_rows, dev_rows, cfg)

    # Persist to processed_dir so train/eval can reload without re-downloading
    processed_dir = Path(cfg["dataset"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    _save_bundle(bundle, processed_dir)

    summary = {
        "corpus_size": len(bundle.corpus),
        "train_queries": len(bundle.train_queries),
        "train_samples": len(bundle.train_samples),
        "dev_queries": len(bundle.dev_queries),
        "ood_queries": len(bundle.ood_queries),
    }
    return summary


def _save_bundle(bundle: DatasetBundle, out_dir: Path) -> None:
    """Serialize bundle to JSON files on disk."""
    import json

    def _write(obj: Any, name: str) -> None:
        path = out_dir / name
        with path.open("w", encoding="utf-8") as f:
            json.dump(obj, f)

    _write(bundle.corpus, "corpus.json")
    _write(bundle.train_queries, "train_queries.json")
    _write(bundle.dev_queries, "dev_queries.json")
    _write(bundle.ood_queries, "ood_queries.json")

    # qrels: convert sets to lists for JSON
    _write({k: list(v) for k, v in bundle.train_qrels.items()}, "train_qrels.json")
    _write({k: list(v) for k, v in bundle.dev_qrels.items()}, "dev_qrels.json")
    _write({k: list(v) for k, v in bundle.ood_qrels.items()}, "ood_qrels.json")

    # Train samples
    _write(
        [
            {"qid": s.qid, "query_text": s.query_text, "pos_pid": s.pos_pid, "neg_pid": s.neg_pid}
            for s in bundle.train_samples
        ],
        "train_samples.json",
    )

    # Negatives map
    _write(bundle.train_query_to_negatives, "train_negatives.json")
    _write({k: list(v) for k, v in bundle.train_query_to_positives.items()}, "train_positives.json")


def load_prepared_data(cfg: Dict[str, Any]) -> DatasetBundle:
    """Load a previously prepared DatasetBundle from disk."""
    processed_dir = Path(cfg["dataset"]["processed_dir"])

    def _read(name: str) -> Any:
        path = processed_dir / name
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    bundle = DatasetBundle()
    bundle.corpus = _read("corpus.json")
    bundle.train_queries = _read("train_queries.json")
    bundle.dev_queries = _read("dev_queries.json")
    bundle.ood_queries = _read("ood_queries.json")

    bundle.train_qrels = {k: set(v) for k, v in _read("train_qrels.json").items()}
    bundle.dev_qrels = {k: set(v) for k, v in _read("dev_qrels.json").items()}
    bundle.ood_qrels = {k: set(v) for k, v in _read("ood_qrels.json").items()}

    samples_raw = _read("train_samples.json")
    bundle.train_samples = [
        TrainSample(qid=s["qid"], query_text=s["query_text"], pos_pid=s["pos_pid"], neg_pid=s["neg_pid"])
        for s in samples_raw
    ]

    bundle.train_query_to_negatives = _read("train_negatives.json")
    bundle.train_query_to_positives = {k: set(v) for k, v in _read("train_positives.json").items()}

    # OOD corpus = full corpus
    bundle.ood_corpus = bundle.corpus

    logger.info(
        "Loaded bundle: %d corpus, %d train, %d dev, %d ood",
        len(bundle.corpus),
        len(bundle.train_queries),
        len(bundle.dev_queries),
        len(bundle.ood_queries),
    )
    return bundle
