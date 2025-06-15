"""WavTokenizer wrapper.

WavTokenizer (Ji et al., ICLR'25) uses a single VQ layer (!) at ~40Hz. It
trades reconstruction fidelity for *very* compact, semantically dense tokens.
That makes it interesting for our probing study: if one codebook entry can be
trained to match phonemes, we'd expect WavTokenizer to do the best.
"""
from __future__ import annotations

import torch
import torchaudio

from .base import Codec


class WavTokenizerCodec(Codec):
    name = "wavtokenizer"
    sample_rate = 24000
    num_quantizers = 1
    frames_per_sec = 40.0   # small-600-24k-v2 variant

    def __init__(self, config_path: str, ckpt_path: str, device: str = "cpu"):
        super().__init__(device)
        from wavtokenizer import WavTokenizer  # type: ignore

        self.model = WavTokenizer.from_pretrained0802(config_path, ckpt_path).to(device).eval()

    @torch.inference_mode()
    def encode(self, wav, src_sr: int = 16000):
        wav = wav.to(self.device)
        if src_sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, src_sr, self.sample_rate)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        # WavTokenizer expects (B, T)
        _, codes = self.model.encode_infer(wav, bandwidth_id=torch.tensor([0]))
        # codes: (1, B, T) -> squeeze first, add Q=1 axis
        codes = codes.squeeze(0).unsqueeze(1)
        return codes  # (B, 1, T)

    @torch.inference_mode()
    def decode(self, tokens):
        # (B, 1, T) -> (1, B, T)
        codes = tokens.squeeze(1).unsqueeze(0).to(self.device)
        features = self.model.codes_to_features(codes)
        audio = self.model.decode(features, bandwidth_id=torch.tensor([0]))
        return audio
