#!/usr/bin/env python
"""Thin wrapper around codecprobe.cli extract so notebooks/tutorials work.

Manifest format (tab-separated):

    utt_id \t /abs/path/to/audio.flac
    ...

A helper `scripts/build_manifest.py` can build one from LibriSpeech/VCTK.
"""
from codecprobe.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["extract"] + __import__("sys").argv[1:]))
