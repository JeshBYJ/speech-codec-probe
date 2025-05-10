"""SpeechTokenizer wrapper.

SpeechTokenizer (Zhang et al., ICLR'24) uses 8 RVQ layers where layer 0 is
trained to match HuBERT semantic features and layers 1-7 capture residual
acoustic detail. We expose that split in .semantic_layer / .acoustic_layers.
"""
from __future__ import annotations

import torch
import torchaudio

from .base import Codec


class SpeechTokenizerCodec(Codec):
    name = "speechtokenizer"
    sample_rate = 16000
    num_quantizers = 8
    frames_per_sec = 50.0
    semantic_layer = 0
    acoustic_layers = tuple(range(1, 8))

    def __init__(self, config_path: str, ckpt_path: str, device: str = "cpu"):
        super().__init__(device)
        from speechtokenizer import SpeechTokenizer  # type: ignore

        self.model = SpeechTokenizer.load_from_checkpoint(config_path, ckpt_path).to(device).eval()

    @torch.inference_mode()
    def encode(self, wav, src_sr: int = 16000):
        wav = wav.to(self.device)
        if src_sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, src_sr, self.sample_rate)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = wav.unsqueeze(1)  # (B, 1, T)
        codes = self.model.encode(wav)  # (Q, B, T)
        return codes.permute(1, 0, 2).contiguous()  # (B, Q, T)

    @torch.inference_mode()
    def decode(self, tokens):
        # (B, Q, T) -> (Q, B, T)
        codes = tokens.permute(1, 0, 2).contiguous().to(self.device)
        audio = self.model.decode(codes)
        return audio.squeeze(1)

    def split_semantic_acoustic(self, tokens):
        """Return (semantic, acoustic) where semantic is (B, 1, T) and
        acoustic is (B, 7, T)."""
        return tokens[:, :1], tokens[:, 1:]
