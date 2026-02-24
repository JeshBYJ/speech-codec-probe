"""Force-alignment helpers: map time-domain phone intervals to frame-level labels."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np


def intervals_to_frame_labels(
    intervals: List[Tuple[int, int, str]],
    phone_to_id: dict,
    n_frames: int,
    sample_rate: int,
    frames_per_sec: float,
) -> np.ndarray:
    """intervals: list of (start_sample, end_sample, phone_str).
    Returns an int array of length n_frames. Each frame gets the phone that
    overlaps its midpoint the most."""
    labels = np.full(n_frames, -100, dtype=np.int64)
    for f in range(n_frames):
        # midpoint of frame f in samples
        t_mid = (f + 0.5) / frames_per_sec * sample_rate
        for a, b, p in intervals:
            if a <= t_mid < b:
                labels[f] = phone_to_id.get(p, -100)
                break
    return labels


def load_textgrid_intervals(path: str | Path, tier: str = "phones"):
    """Parse a Praat .TextGrid file and return intervals for a single tier.

    We don't bother with a full parser; just enough to recover
    (xmin, xmax, text) rows from IntervalTiers.
    """
    lines = Path(path).read_text().splitlines()
    in_tier = False
    out: List[Tuple[float, float, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith(f'name = "{tier}"'):
            in_tier = True
        elif in_tier and line.startswith('name = "'):
            # next tier started, stop
            break
        elif in_tier and line.startswith("xmin = "):
            xmin = float(line.split("=")[1])
            xmax = float(lines[i + 1].split("=")[1])
            text = lines[i + 2].split("=")[1].strip().strip('"')
            out.append((xmin, xmax, text))
            i += 2
        i += 1
    return out
