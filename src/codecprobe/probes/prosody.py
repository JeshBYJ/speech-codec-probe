"""Prosody probes: pitch (F0) and energy regression.

We frame-align f0 and log-energy to the codec's frame rate and regress from
codec-token embeddings. Pitch is computed with pyworld (DIO+StoneMask).
Energy is the log-power of the framed signal.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .base import TokenEmbedder, ProbeConfig


def compute_f0_pyworld(wav_np: np.ndarray, sr: int, frame_period_ms: float) -> np.ndarray:
    """Return F0 in Hz (0 for unvoiced frames).

    NB: pyworld's frame_period is in ms; make sure to pass the codec's
    frame period (1000 / frames_per_sec), not the audio hop. The prosody
    probe scope is regression on voiced frames only — we do NOT try to
    model voicing from tokens because half the codecs don't explicitly
    represent it and the signal gets lost in the noise.
    """
    try:
        import pyworld as pw  # type: ignore
    except ImportError as e:
        raise ImportError("install pyworld to use prosody probe") from e
    f0, t = pw.dio(wav_np.astype(np.float64), sr, frame_period=frame_period_ms)
    f0 = pw.stonemask(wav_np.astype(np.float64), f0, t, sr)
    return f0.astype(np.float32)


def compute_log_energy(wav: torch.Tensor, frame_size: int, hop: int) -> torch.Tensor:
    # wav (T,) -> (n_frames,)
    framed = wav.unfold(0, frame_size, hop)
    e = (framed ** 2).mean(dim=-1).clamp_min(1e-9).log10()
    return e


class ProsodyProbe(nn.Module):
    """Regresses F0 (Hz) and log-energy jointly."""

    def __init__(self, cfg: ProbeConfig):
        super().__init__()
        self.embedder = TokenEmbedder(cfg)
        self.dropout = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.embed_dim, 2)  # f0, log_energy

    def forward(self, tokens):
        x = self.embedder(tokens)
        return self.head(self.dropout(x))

    def compute_loss(self, tokens, f0_log_energy, mask=None):
        pred = self(tokens)             # (B, T, 2)
        target = f0_log_energy          # (B, T, 2)
        loss = nn.functional.mse_loss(pred, target, reduction="none")
        if mask is not None:
            loss = loss * mask.unsqueeze(-1)
            loss = loss.sum() / mask.sum().clamp_min(1) / 2
        else:
            loss = loss.mean()
        return loss, {"loss": loss.item()}
