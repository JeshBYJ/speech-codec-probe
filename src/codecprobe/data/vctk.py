"""VCTK loader + train/test split by SPEAKER (not by utterance).

Default split: first 80 speakers by ID -> train, rest -> test.
This matches the 'unseen-speaker' probe setting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class VCTKUtterance:
    utt_id: str
    audio_path: Path
    transcript_path: Path
    speaker: str


def _speakers(root: Path) -> List[str]:
    wav_root = root / "wav48_silence_trimmed"
    if not wav_root.exists():
        wav_root = root / "wav48"
    return sorted(p.name for p in wav_root.iterdir() if p.is_dir())


def split_speakers(root: str | Path, n_train: int = 80, seed: int = 1):
    import random

    rng = random.Random(seed)
    spks = _speakers(Path(root))
    rng.shuffle(spks)
    return spks[:n_train], spks[n_train:]


def load_utterances_for_speakers(root: str | Path, speakers: List[str]) -> List[VCTKUtterance]:
    root = Path(root)
    wav_root = root / "wav48_silence_trimmed"
    if not wav_root.exists():
        wav_root = root / "wav48"
    txt_root = root / "txt"
    utts = []
    for spk in speakers:
        for wav in sorted((wav_root / spk).glob("*.flac")) + sorted((wav_root / spk).glob("*.wav")):
            uid = wav.stem
            utts.append(
                VCTKUtterance(
                    utt_id=uid,
                    audio_path=wav,
                    transcript_path=txt_root / spk / f"{uid}.txt",
                    speaker=spk,
                )
            )
    return utts
