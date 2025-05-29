#!/usr/bin/env python
"""Train a linear probe on extracted codec tokens.

Usage:
    python scripts/train_probe.py \\
        --probe phoneme \\
        --codec encodec_24khz \\
        --tokens_dir cache/encodec_24khz/ls-100 \\
        --labels_dir cache/phoneme_labels/ls-100 \\
        --epochs 10
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from codecprobe.probes.base import ProbeConfig
from codecprobe.probes.phoneme import PhonemeProbe, NUM_PHONES
from codecprobe.probes.speaker import SpeakerProbe
from codecprobe.probes.prosody import ProsodyProbe


PROBES = {
    "phoneme": (PhonemeProbe, {"num_classes": NUM_PHONES}),
    "speaker": (SpeakerProbe, {}),
    "prosody": (ProsodyProbe, {}),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--probe", choices=list(PROBES), required=True)
    p.add_argument("--codec", required=True, help="codec name, used for output path only")
    p.add_argument("--tokens_dir", type=Path, required=True)
    p.add_argument("--labels_dir", type=Path, required=True)
    p.add_argument("--num_speakers", type=int, default=0)
    p.add_argument("--num_quantizers", type=int, default=8)
    p.add_argument("--codebook_size", type=int, default=1024)
    p.add_argument("--embed_dim", type=int, default=256)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("runs/probe"))
    return p.parse_args()


def build_probe(args) -> torch.nn.Module:
    cls, extra = PROBES[args.probe]
    cfg = ProbeConfig(
        codebook_size=args.codebook_size,
        num_quantizers=args.num_quantizers,
        embed_dim=args.embed_dim,
        num_classes=args.num_speakers if args.probe == "speaker" else extra.get("num_classes", 2),
    )
    return cls(cfg)


def main():
    args = parse_args()
    probe = build_probe(args).to(args.device)
    # NOTE: dataset loader wiring intentionally left out of this script so it
    # can be swapped per corpus; see scripts/extract_tokens.py for the format.
    raise SystemExit("TODO: wire dataset here - will be plugged in by run_all.sh")


if __name__ == "__main__":
    main()
