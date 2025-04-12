"""Small audio utilities: load, resample, chunk."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator

import torch
import torchaudio


def load_audio(path: str | Path, target_sr: int = 16000, mono: bool = True) -> torch.Tensor:
    wav, sr = torchaudio.load(str(path))
    if mono and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0)  # (T,)


def chunk_waveform(wav: torch.Tensor, chunk_size: int, hop: int | None = None) -> Iterator[torch.Tensor]:
    """Yield (possibly overlapping) chunks. Last chunk may be shorter."""
    hop = hop or chunk_size
    n = wav.shape[-1]
    if n <= chunk_size:
        yield wav
        return
    for start in range(0, n, hop):
        end = min(start + chunk_size, n)
        yield wav[..., start:end]
        if end == n:
            break


def pad_to_multiple(wav: torch.Tensor, multiple: int) -> torch.Tensor:
    n = wav.shape[-1]
    pad = (multiple - n % multiple) % multiple
    if pad == 0:
        return wav
    return torch.nn.functional.pad(wav, (0, pad))


def samples_to_frames(n_samples: int, sample_rate: int, frames_per_sec: float) -> int:
    # NOTE: round, not floor. floor causes off-by-one on boundary frames,
    # which makes forced-alignment targets line up to the wrong frame.
    return int(round(n_samples / sample_rate * frames_per_sec))
