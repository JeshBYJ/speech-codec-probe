"""LibriSpeech loader.

We expect the standard kaldi-style layout with 'train-clean-100', 'dev-clean',
'test-clean' folders containing `{speaker}/{chapter}/*.flac` and a
`.trans.txt` transcript file per chapter.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List


@dataclass
class Utterance:
    utt_id: str
    audio_path: Path
    text: str
    speaker: str


def parse_trans_file(trans_path: Path) -> List[Utterance]:
    utts: List[Utterance] = []
    chapter_dir = trans_path.parent
    for line in trans_path.read_text().splitlines():
        if not line.strip():
            continue
        utt_id, _, text = line.partition(" ")
        audio = chapter_dir / f"{utt_id}.flac"
        speaker = utt_id.split("-")[0]
        utts.append(Utterance(utt_id, audio, text, speaker))
    return utts


def load_split(root: str | Path, split: str = "dev-clean") -> List[Utterance]:
    root = Path(root) / split
    if not root.exists():
        raise FileNotFoundError(f"LibriSpeech split not found: {root}")
    utts: List[Utterance] = []
    for trans in root.rglob("*.trans.txt"):
        utts.extend(parse_trans_file(trans))
    return utts


def iter_utterances(root: str | Path, split: str = "dev-clean") -> Iterator[Utterance]:
    yield from load_split(root, split)
