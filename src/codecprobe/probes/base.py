"""Base classes for linear probes on codec tokens.

A probe takes a (B, Q, T) codec-token tensor, embeds each codebook entry into
a small vector, sums across codebooks, and feeds the resulting frame-level
sequence into a small classifier.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class ProbeConfig:
    codebook_size: int = 1024
    num_quantizers: int = 8
    embed_dim: int = 256
    num_classes: int = 41       # overridden per task
    dropout: float = 0.1


class TokenEmbedder(nn.Module):
    """Sum of per-codebook embeddings. Cheap but works surprisingly well."""

    def __init__(self, cfg: ProbeConfig):
        super().__init__()
        self.embeds = nn.ModuleList(
            [nn.Embedding(cfg.codebook_size, cfg.embed_dim) for _ in range(cfg.num_quantizers)]
        )

    def forward(self, tokens: torch.LongTensor) -> torch.Tensor:
        # tokens: (B, Q, T) -> (B, T, D)
        B, Q, T = tokens.shape
        out = 0
        for q in range(Q):
            out = out + self.embeds[q](tokens[:, q, :])
        return out


class LinearProbe(nn.Module):
    """Embedder + linear head. Single hidden FC + classifier."""

    def __init__(self, cfg: ProbeConfig):
        super().__init__()
        self.cfg = cfg
        self.embedder = TokenEmbedder(cfg)
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(cfg.embed_dim, cfg.num_classes)

    def forward(self, tokens):
        x = self.embedder(tokens)
        x = self.dropout(x)
        return self.fc(x)

    def compute_loss(self, tokens, targets, mask=None):  # override per task
        raise NotImplementedError

    @property
    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
