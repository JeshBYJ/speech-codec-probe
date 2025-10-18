"""Token extraction for a whole corpus.

Given a codec + a manifest file of audio paths, dump per-utterance token
arrays to disk. We use npz (per utterance) because:
    - it's simple, no serialization lib
    - the extraction step is I/O bound anyway
    - training-time loader can mmap if we ever need to

Token extraction is cached: if `out_dir / {uid}.npz` exists, we skip it.
This matters because extracting LibriSpeech-100 through Mimi takes ~40 min on
a single A100 — you don't want to re-run if the probe training crashes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .utils.audio import load_audio


def _load_manifest(path: Path) -> list[tuple[str, Path]]:
    """Each line: utt_id\\tpath_to_audio"""
    utts = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        utt_id, audio_path = line.split("\t")
        utts.append((utt_id, Path(audio_path)))
    return utts


def _pad_collate(wavs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([w.shape[-1] for w in wavs])
    max_len = int(lengths.max().item())
    batch = torch.zeros(len(wavs), max_len)
    for i, w in enumerate(wavs):
        batch[i, : w.shape[-1]] = w
    return batch, lengths


def extract_tokens(codec, manifest: Path, out_dir: Path, batch_size: int = 4):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    utts = _load_manifest(manifest)

    # process in batches; for long clips the codec wrapper itself chunks.
    batch: list[tuple[str, torch.Tensor]] = []

    def _flush(batch):
        if not batch:
            return
        ids = [x[0] for x in batch]
        wavs = [x[1] for x in batch]
        wav_batch, lengths = _pad_collate(wavs)
        tokens = codec.encode(wav_batch, src_sr=codec.sample_rate)
        tokens = tokens.cpu().numpy()
        # trim padding according to lengths -> frames
        frame_rate = codec.frames_per_sec
        sr = codec.sample_rate
        for i, uid in enumerate(ids):
            n_frames = int(round(lengths[i].item() / sr * frame_rate))
            t = tokens[i, :, :n_frames]
            np.savez_compressed(out_dir / f"{uid}.npz", tokens=t)

    for uid, audio_path in tqdm(utts, desc="extract"):
        if (out_dir / f"{uid}.npz").exists():
            continue
        try:
            wav = load_audio(audio_path, target_sr=codec.sample_rate)
        except Exception as e:
            print(f"[WARN] {uid}: {e}")
            continue
        batch.append((uid, wav))
        if len(batch) >= batch_size:
            _flush(batch)
            batch = []
    _flush(batch)
