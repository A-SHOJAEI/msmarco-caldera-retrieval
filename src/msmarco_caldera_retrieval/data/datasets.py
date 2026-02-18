"""Dataset bundle for MS MARCO passage retrieval.

Loads data from HuggingFace ``datasets`` library using the official
MS MARCO passage-ranking splits.  A small dev subset is used for
tractable evaluation on a single GPU.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass
class TrainSample:
    qid: str
    query_text: str
    pos_pid: str
    neg_pid: str


@dataclass
class DatasetBundle:
    """All data needed for training and evaluation."""

    corpus: Dict[str, str] = field(default_factory=dict)
    train_queries: Dict[str, str] = field(default_factory=dict)
    dev_queries: Dict[str, str] = field(default_factory=dict)
    train_qrels: Dict[str, Set[str]] = field(default_factory=dict)
    dev_qrels: Dict[str, Set[str]] = field(default_factory=dict)
    train_samples: List[TrainSample] = field(default_factory=list)
    train_query_to_positives: Dict[str, Set[str]] = field(default_factory=dict)
    train_query_to_negatives: Dict[str, List[str]] = field(default_factory=dict)

    # OOD evaluation (optional; when unavailable, falls back to dev)
    ood_corpus: Dict[str, str] = field(default_factory=dict)
    ood_queries: Dict[str, str] = field(default_factory=dict)
    ood_qrels: Dict[str, Set[str]] = field(default_factory=dict)
