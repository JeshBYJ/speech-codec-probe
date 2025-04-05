"""Frame-level phoneme classification probe.

Given codec tokens + frame-aligned phoneme labels, train a tiny linear probe
and report per-phoneme accuracy. The choice of CE (not CTC) is deliberate --
we *want* frame alignment: forced-alignment labels make the setting clean.
"""
from __future__ import annotations

import torch
from torch import nn

from .base import LinearProbe, ProbeConfig


# Standard CMU-ish reduced set. ~40 classes + blank.
CMU_PHONEMES = [
    "SIL", "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M",
    "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
]
NUM_PHONES = len(CMU_PHONEMES)


class PhonemeProbe(LinearProbe):
    def __init__(self, cfg: ProbeConfig):
        cfg.num_classes = NUM_PHONES
        super().__init__(cfg)

    def compute_loss(self, tokens, targets, mask=None):
        logits = self(tokens)          # (B, T, C)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
        )
        preds = logits.argmax(-1)
        if mask is not None:
            correct = ((preds == targets) & mask).sum().item()
            total = mask.sum().item()
        else:
            correct = (preds == targets).sum().item()
            total = targets.numel()
        acc = correct / max(total, 1)
        return loss, {"loss": loss.item(), "acc": acc}
