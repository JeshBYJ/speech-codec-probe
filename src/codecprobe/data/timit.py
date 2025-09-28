"""TIMIT loader.

TIMIT ships hand-crafted phoneme labels -> perfect for the phoneme probe.
We use the NIST sentences in the standard 462/168 train/test split, dropping
SA sentences (both splits share them) as is conventional.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class TIMITUtterance:
    utt_id: str
    audio_path: Path
    phn_path: Path
    wrd_path: Path
    speaker: str
    dialect: str


# Mapping from the original 61-phone set to the reduced 39-phone set.
# Standard in the TIMIT recognition literature (Lee & Hon 1989).
PHONE61_TO_PHONE39 = {
    "ao": "aa", "ax": "ah", "ax-h": "ah", "axr": "er", "hv": "hh",
    "ix": "ih", "el": "l", "em": "m", "en": "n", "nx": "n", "eng": "ng",
    "zh": "sh", "ux": "uw", "pcl": "sil", "tcl": "sil", "kcl": "sil",
    "bcl": "sil", "dcl": "sil", "gcl": "sil", "h#": "sil", "pau": "sil",
    "epi": "sil", "q": "sil",
}


def map_phone(p: str) -> str:
    return PHONE61_TO_PHONE39.get(p, p)


def load_split(root: str | Path, split: str = "TEST") -> List[TIMITUtterance]:
    root = Path(root) / split
    utts = []
    for wav in root.rglob("*.WAV"):
        uid = wav.stem
        if uid.startswith("SA"):
            continue
        speaker = wav.parent.name
        dialect = wav.parent.parent.name
        utts.append(
            TIMITUtterance(
                utt_id=f"{dialect}_{speaker}_{uid}",
                audio_path=wav,
                phn_path=wav.with_suffix(".PHN"),
                wrd_path=wav.with_suffix(".WRD"),
                speaker=speaker,
                dialect=dialect,
            )
        )
    return utts


def parse_phn_file(path: Path, sample_rate: int = 16000):
    """Returns list of (start_samp, end_samp, phone_str)."""
    rows = []
    for line in path.read_text().splitlines():
        a, b, p = line.split()
        rows.append((int(a), int(b), p))
    return rows
