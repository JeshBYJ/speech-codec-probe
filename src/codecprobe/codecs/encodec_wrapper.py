"""EnCodec wrapper.

Uses the HuggingFace port of Meta's EnCodec. 24kHz model, 6 codebooks at 75Hz.
"""
import torch
import torchaudio

from .base import Codec


class EncodecCodec(Codec):
    name = "encodec_24khz"
    sample_rate = 24000
    num_quantizers = 8           # we expose up to 8; default use is 6
    frames_per_sec = 75.0

    def __init__(self, bandwidth: float = 6.0, device: str = "cpu"):
        super().__init__(device)
        # Lazy import so users who only want DAC don't need transformers
        from transformers import EncodecModel  # type: ignore

        self.model = EncodecModel.from_pretrained("facebook/encodec_24khz").to(device).eval()
        self.bandwidth = bandwidth

    def _resample(self, wav: torch.Tensor, src_sr: int) -> torch.Tensor:
        if src_sr == self.sample_rate:
            return wav
        return torchaudio.functional.resample(wav, src_sr, self.sample_rate)

    MAX_CHUNK_SEC = 30.0   # avoid OOM on long clips

    @torch.inference_mode()
    def encode(self, wav, src_sr: int = 16000):
        wav = self._resample(wav.to(self.device), src_sr)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        # EncodecModel expects (B, C, T). assume mono
        wav = wav.unsqueeze(1)

        max_samples = int(self.MAX_CHUNK_SEC * self.sample_rate)
        if wav.size(-1) <= max_samples:
            out = self.model.encode(wav, bandwidth=self.bandwidth)
            return out.audio_codes[0]  # (B, Q, T)

        # stitch long clips
        chunks = []
        for s in range(0, wav.size(-1), max_samples):
            seg = wav[..., s:s + max_samples]
            out = self.model.encode(seg, bandwidth=self.bandwidth)
            chunks.append(out.audio_codes[0])
        return torch.cat(chunks, dim=-1)

    @torch.inference_mode()
    def decode(self, tokens):
        # expects (1, B, Q, T)
        codes = tokens.unsqueeze(0).to(self.device)
        audio = self.model.decode(codes, audio_scales=[None])[0]
        return audio.squeeze(1)
