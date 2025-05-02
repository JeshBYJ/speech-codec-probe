"""Speaker identification probe.

Unlike phoneme probe which is frame-level, speaker id is an utterance-level
classification task. We pool frame embeddings and classify.

Eval protocol: train/test split must have DISJOINT speakers for anything
interesting to report; otherwise the probe just memorizes IDs.
"""
from __future__ import annotations

import torch
from torch import nn

from .base import TokenEmbedder, ProbeConfig


class SpeakerProbe(nn.Module):
    def __init__(self, cfg: ProbeConfig, pooling: str = "mean"):
        super().__init__()
        self.cfg = cfg
        self.embedder = TokenEmbedder(cfg)
        self.pooling = pooling
        self.dropout = nn.Dropout(cfg.dropout)
        # small 2-layer MLP. a pure linear head is *too* underfit on large
        # speaker sets (1000+ ids on VoxCeleb-like splits).
        self.hidden = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
            nn.GELU(),
        )
        self.fc = nn.Linear(cfg.embed_dim, cfg.num_classes)

    def forward(self, tokens, lengths: torch.Tensor | None = None):
        x = self.embedder(tokens)  # (B, T, D)
        if lengths is not None:
            mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
            denom = lengths.clamp_min(1).float().unsqueeze(-1)
            pooled = x.sum(dim=1) / denom if self.pooling == "mean" else x.amax(dim=1)
        else:
            pooled = x.mean(dim=1) if self.pooling == "mean" else x.amax(dim=1)
        return self.fc(self.dropout(self.hidden(pooled)))

    def compute_loss(self, tokens, targets, lengths=None):
        logits = self(tokens, lengths)
        loss = nn.functional.cross_entropy(logits, targets)
        preds = logits.argmax(-1)
        acc = (preds == targets).float().mean().item()
        return loss, {"loss": loss.item(), "acc": acc}
