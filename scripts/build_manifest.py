#!/usr/bin/env python
"""Build a manifest file from a LibriSpeech/VCTK/TIMIT root.

    python scripts/build_manifest.py --corpus librispeech --root data/LibriSpeech --split dev-clean > manifest.tsv
"""
from __future__ import annotations

import argparse
from pathlib import Path


def build_librispeech(root: Path, split: str):
    from codecprobe.data.librispeech import load_split
    for u in load_split(root, split):
        print(f"{u.utt_id}\t{u.audio_path}")


def build_vctk(root: Path, split: str):
    from codecprobe.data.vctk import split_speakers, load_utterances_for_speakers
    train, test = split_speakers(root)
    speakers = train if split == "train" else test
    for u in load_utterances_for_speakers(root, speakers):
        print(f"{u.utt_id}\t{u.audio_path}")


def build_timit(root: Path, split: str):
    from codecprobe.data.timit import load_split
    for u in load_split(root, split.upper()):
        print(f"{u.utt_id}\t{u.audio_path}")


BUILDERS = {"librispeech": build_librispeech, "vctk": build_vctk, "timit": build_timit}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", choices=list(BUILDERS), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", required=True)
    args = p.parse_args()
    BUILDERS[args.corpus](args.root, args.split)


if __name__ == "__main__":
    main()
