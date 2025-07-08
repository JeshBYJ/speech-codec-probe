"""Mimi (Moshi) codec wrapper.

Mimi is Kyutai's streaming codec: 12.5Hz frames, 32 codebooks, first codebook
carries semantic distillation from WavLM. Running at 24kHz with a frame rate
that's 4x lower than EnCodec -- so lots more of the work is being done by the
codec's decoder model.
"""
from __future__ import annotations

import torch
import torchaudio

from .base import Codec


class MimiCodec(Codec):
    name = "mimi"
    sample_rate = 24000
    num_quantizers = 32
    frames_per_sec = 12.5

    def __init__(self, n_q: int | None = 8, device: str = "cpu"):
        super().__init__(device)
        from moshi.models import loaders  # type: ignore

        self.model = loaders.get_mimi(loaders.MIMI_NAME, device=device).eval()
        self.n_q = n_q or self.num_quantizers
        # Mimi supports variable num codebooks at inference
        self.model.set_num_codebooks(self.n_q)

    @torch.inference_mode()
    def encode(self, wav, src_sr: int = 16000):
        wav = wav.to(self.device)
        if src_sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, src_sr, self.sample_rate)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = wav.unsqueeze(1)  # (B, 1, T)
        codes = self.model.encode(wav)
        return codes  # (B, Q, T)

    @torch.inference_mode()
    def decode(self, tokens):
        audio = self.model.decode(tokens.to(self.device))
        return audio.squeeze(1)
