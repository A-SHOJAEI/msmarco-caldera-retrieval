from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HashTextEncoder(nn.Module):
    """Lightweight hash-based text encoder (baseline / ablation only)."""

    def __init__(self, vocab_buckets: int, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_buckets + 1, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(embedding_dim, embedding_dim)

    def encode_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        tok = self.embedding(input_ids)
        tok = self.dropout(tok)
        tok = self.proj(tok)
        tok = tok * attention_mask.unsqueeze(-1)
        return tok

    def encode_pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        tok = self.encode_tokens(input_ids, attention_mask)
        denom = attention_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = tok.sum(dim=1) / denom
        return F.normalize(pooled, dim=-1)


class TransformerTextEncoder(nn.Module):
    """Encoder backed by a pretrained sentence-transformer.

    Uses ``sentence-transformers`` to load a pretrained model and adds
    a learned projection head to map to the desired embedding dimension.
    Token-level representations are obtained from the last hidden state
    of the underlying transformer.
    """

    def __init__(
        self,
        model_name: str,
        embedding_dim: int,
        max_length: int,
        dropout: float,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        self.proj = nn.Linear(hidden_size, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.max_length = max_length
        self._model_name = model_name

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def _tokenize(self, texts: list[str], device: torch.device) -> dict:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.to(device) for k, v in encoded.items()}

    def encode_tokens_from_text(self, texts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (token_embeddings, attention_mask) from raw text."""
        inputs = self._tokenize(texts, device)
        outputs = self.backbone(**inputs)
        tok = self.dropout(self.proj(outputs.last_hidden_state))
        mask = inputs["attention_mask"].float()
        tok = tok * mask.unsqueeze(-1)
        return tok, mask

    def encode_pooled_from_text(self, texts: list[str], device: torch.device) -> torch.Tensor:
        """Return normalized pooled embeddings from raw text."""
        tok, mask = self.encode_tokens_from_text(texts, device)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = tok.sum(dim=1) / denom
        return F.normalize(pooled, dim=-1)

    # Fallback: accept pre-tokenized hash IDs (ignored; uses stored text)
    def encode_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "TransformerTextEncoder requires raw text input; "
            "use encode_tokens_from_text() instead."
        )

    def encode_pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "TransformerTextEncoder requires raw text input; "
            "use encode_pooled_from_text() instead."
        )


class DualEncoderRetriever(nn.Module):
    """Two-tower retriever supporting both hash and transformer encoders.

    When ``encoder_type="transformer"``, the model uses a shared
    TransformerTextEncoder backbone (query and doc share weights, as
    is standard in sentence-transformer dual encoders).

    When ``encoder_type="hash"`` (the default), separate hash encoders
    are used for queries and documents for backward compatibility.
    """

    def __init__(
        self,
        vocab_buckets: int = 50000,
        embedding_dim: int = 128,
        dropout: float = 0.1,
        encoder_type: str = "hash",
        transformer_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_length: int = 64,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type

        if encoder_type == "transformer":
            # Shared encoder for queries and docs
            self.shared_encoder = TransformerTextEncoder(
                model_name=transformer_model,
                embedding_dim=embedding_dim,
                max_length=max_length,
                dropout=dropout,
                freeze_backbone=freeze_backbone,
            )
            self.query_encoder = self.shared_encoder
            self.doc_encoder = self.shared_encoder
        else:
            self.query_encoder = HashTextEncoder(vocab_buckets, embedding_dim, dropout)
            self.doc_encoder = HashTextEncoder(vocab_buckets, embedding_dim, dropout)

    def encode_queries(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.query_encoder.encode_pooled(input_ids, attention_mask)

    def encode_docs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.doc_encoder.encode_pooled(input_ids, attention_mask)

    def encode_queries_from_text(self, texts: list[str], device: torch.device) -> torch.Tensor:
        if self.encoder_type == "transformer":
            return self.shared_encoder.encode_pooled_from_text(texts, device)
        raise NotImplementedError("Text-based encoding requires encoder_type='transformer'")

    def encode_docs_from_text(self, texts: list[str], device: torch.device) -> torch.Tensor:
        if self.encoder_type == "transformer":
            return self.shared_encoder.encode_pooled_from_text(texts, device)
        raise NotImplementedError("Text-based encoding requires encoder_type='transformer'")

    def encode_query_tokens_from_text(self, texts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.encoder_type == "transformer":
            return self.shared_encoder.encode_tokens_from_text(texts, device)
        raise NotImplementedError("Text-based token encoding requires encoder_type='transformer'")

    def encode_doc_tokens_from_text(self, texts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.encoder_type == "transformer":
            return self.shared_encoder.encode_tokens_from_text(texts, device)
        raise NotImplementedError("Text-based token encoding requires encoder_type='transformer'")


class LateInteractionReranker(nn.Module):
    """CALDERA-style reranker with MaxSim late interaction.

    Supports two reranking heads:
      - ``maxsim``: ColBERT-style late interaction (token-level max-sim)
      - ``cls_dot``: pooled dot-product (ablation)

    When calibration is enabled, a learned temperature parameter is
    trained jointly with the reranker and refined post-hoc via LBFGS.
    """

    def __init__(
        self,
        dual_encoder: DualEncoderRetriever,
        head: str = "maxsim",
        calibration_enabled: bool = True,
    ) -> None:
        super().__init__()
        if head not in {"maxsim", "cls_dot"}:
            raise ValueError(f"Unsupported reranker head: {head}")
        self.dual_encoder = dual_encoder
        self.head = head
        self.calibration_enabled = calibration_enabled

        if calibration_enabled:
            self.log_temperature = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("fixed_temperature", torch.ones(1))

    def temperature(self) -> torch.Tensor:
        if self.calibration_enabled:
            return F.softplus(self.log_temperature) + 1e-4
        return self.fixed_temperature

    def raw_score(
        self,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor,
        doc_ids: torch.Tensor,
        doc_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Score using pre-tokenized (hash) inputs."""
        if self.head == "cls_dot":
            q = self.dual_encoder.encode_queries(query_ids, query_mask)
            d = self.dual_encoder.encode_docs(doc_ids, doc_mask)
            return (q * d).sum(dim=-1)

        q_tok = self.dual_encoder.query_encoder.encode_tokens(query_ids, query_mask)
        d_tok = self.dual_encoder.doc_encoder.encode_tokens(doc_ids, doc_mask)
        q_tok = F.normalize(q_tok, dim=-1)
        d_tok = F.normalize(d_tok, dim=-1)

        sim = torch.einsum("bqd,bkd->bqk", q_tok, d_tok)
        sim = sim.masked_fill(~doc_mask.bool().unsqueeze(1), -1e4)
        max_sim = sim.max(dim=-1).values
        max_sim = max_sim * query_mask
        denom = query_mask.sum(dim=-1).clamp(min=1.0)
        return max_sim.sum(dim=-1) / denom

    def raw_score_from_text(
        self,
        query_texts: list[str],
        doc_texts: list[str],
        device: torch.device,
    ) -> torch.Tensor:
        """Score using raw text inputs (transformer encoder)."""
        if self.head == "cls_dot":
            q = self.dual_encoder.encode_queries_from_text(query_texts, device)
            d = self.dual_encoder.encode_docs_from_text(doc_texts, device)
            return (q * d).sum(dim=-1)

        q_tok, q_mask = self.dual_encoder.encode_query_tokens_from_text(query_texts, device)
        d_tok, d_mask = self.dual_encoder.encode_doc_tokens_from_text(doc_texts, device)
        q_tok = F.normalize(q_tok, dim=-1)
        d_tok = F.normalize(d_tok, dim=-1)

        sim = torch.einsum("bqd,bkd->bqk", q_tok, d_tok)
        sim = sim.masked_fill(~d_mask.bool().unsqueeze(1), -1e4)
        max_sim = sim.max(dim=-1).values
        max_sim = max_sim * q_mask
        denom = q_mask.sum(dim=-1).clamp(min=1.0)
        return max_sim.sum(dim=-1) / denom

    def calibrated_probs(self, scores: torch.Tensor) -> torch.Tensor:
        temp = self.temperature()
        return torch.sigmoid(scores / temp)
