"""Minimal example: probe a codec on a handful of utterances.

Builds tokens for a tiny dev subset, trains a phoneme probe, prints
frame-level accuracy.  This is what you run before `run_all.sh` to make
sure your codec/probe wiring works end-to-end on one sample.
"""
from __future__ import annotations

from pathlib import Path

import torch

from codecprobe.codecs.encodec_wrapper import EncodecCodec
from codecprobe.probes.base import ProbeConfig
from codecprobe.probes.phoneme import PhonemeProbe, NUM_PHONES
from codecprobe.utils.audio import load_audio, samples_to_frames


def main(wav_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    codec = EncodecCodec(bandwidth=3.0, device=device)  # 4 codebooks
    wav = load_audio(wav_path, target_sr=codec.sample_rate)
    tokens = codec.encode(wav.unsqueeze(0), src_sr=codec.sample_rate)
    print(f"tokens shape: {tuple(tokens.shape)}  (B, Q, T)")
    print(f"frames at {codec.frames_per_sec} Hz: "
          f"{samples_to_frames(wav.size(-1), codec.sample_rate, codec.frames_per_sec)}")

    # Dummy labels for demo: random phoneme per frame
    B, Q, T = tokens.shape
    cfg = ProbeConfig(codebook_size=1024, num_quantizers=Q, embed_dim=128,
                      num_classes=NUM_PHONES)
    probe = PhonemeProbe(cfg).to(device)
    dummy_targets = torch.randint(0, NUM_PHONES, (B, T), device=device)
    loss, stats = probe.compute_loss(tokens.to(device), dummy_targets)
    print("sanity loss:", stats["loss"])


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
