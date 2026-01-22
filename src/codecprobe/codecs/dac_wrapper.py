"""Descript Audio Codec wrapper.

Uses the `descript-audio-codec` package. DAC ships several rates; we default to
the 16 kHz speech-focused checkpoint which has 12 codebooks at 50 Hz.
"""
import torch
import torchaudio

from .base import Codec


_MODEL_URLS = {
    # tag -> model_type, model_bitrate
    "16khz": ("16khz", "8kbps"),
    "24khz": ("24khz", "8kbps"),
    "44khz": ("44khz", "8kbps"),
}


class DACCodec(Codec):
    name = "dac_16khz"
    sample_rate = 16000
    num_quantizers = 12
    frames_per_sec = 50.0

    def __init__(self, variant: str = "16khz", device: str = "cpu"):
        super().__init__(device)
        import dac  # type: ignore

        model_type, bitrate = _MODEL_URLS[variant]
        path = dac.utils.download(model_type=model_type, model_bitrate=bitrate)
        self.model = dac.DAC.load(path).to(device).eval()
        self.sample_rate = self.model.sample_rate
        self.num_quantizers = self.model.n_codebooks
        self.frames_per_sec = self.model.sample_rate / self.model.hop_length

    @torch.inference_mode()
    def encode(self, wav, src_sr: int = 16000):
        wav = wav.to(self.device)
        if src_sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, src_sr, self.sample_rate)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        # DAC expects (B, 1, T). If incoming is 24kHz we resample above.
        wav = wav.unsqueeze(1)
        # `preprocess` pads to hop_length AND applies a per-sample normalize.
        # The normalize is important: DAC was trained on roughly peak-normalized
        # audio and produces nonsense tokens if you skip it.
        wav = self.model.preprocess(wav, self.sample_rate)
        z, codes, *_ = self.model.encode(wav)
        return codes  # (B, Q, T)

    @torch.inference_mode()
    def decode(self, tokens):
        z = self.model.quantizer.from_codes(tokens.to(self.device))[0]
        audio = self.model.decode(z)
        return audio.squeeze(1)
