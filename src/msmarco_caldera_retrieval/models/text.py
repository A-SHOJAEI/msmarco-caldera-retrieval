from __future__ import annotations

import hashlib
import re
from typing import Iterable, List, Tuple

import torch

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def stable_token_id(token: str, vocab_buckets: int) -> int:
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) % vocab_buckets) + 1


def tokenize(text: str, max_length: int, vocab_buckets: int) -> List[int]:
    tokens = _TOKEN_RE.findall(text.lower())
    ids = [stable_token_id(tok, vocab_buckets) for tok in tokens[:max_length]]
    return ids


def collate_texts(
    texts: Iterable[str],
    max_length: int,
    vocab_buckets: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ids_list = [tokenize(t, max_length=max_length, vocab_buckets=vocab_buckets) for t in texts]
    batch_size = len(ids_list)
    input_ids = torch.zeros((batch_size, max_length), dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, max_length), dtype=torch.float32, device=device)

    for i, ids in enumerate(ids_list):
        trunc = ids[:max_length]
        if trunc:
            input_ids[i, : len(trunc)] = torch.tensor(trunc, dtype=torch.long, device=device)
            attention_mask[i, : len(trunc)] = 1.0

    return input_ids, attention_mask
