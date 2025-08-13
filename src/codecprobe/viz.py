"""Plot helpers: per-layer / per-codec heatmaps."""
from __future__ import annotations

import json
from pathlib import Path


def _load_results(results_dir: Path):
    # Expect one result.json per (codec, probe, rvq_layer) combo
    rows = []
    for p in Path(results_dir).rglob("result.json"):
        d = json.loads(p.read_text())
        rows.append(d)
    return rows


def plot_heatmap(results_dir: Path, out_path: Path):
    import numpy as np
    import matplotlib.pyplot as plt

    rows = _load_results(results_dir)
    if not rows:
        raise RuntimeError(f"no result.json under {results_dir}")

    codecs = sorted({r["codec"] for r in rows})
    probes = sorted({r["probe"] for r in rows})
    M = np.full((len(codecs), len(probes)), np.nan)
    for r in rows:
        i = codecs.index(r["codec"])
        j = probes.index(r["probe"])
        M[i, j] = r["test_acc"]

    fig, ax = plt.subplots(figsize=(1.2 + 0.8 * len(probes), 0.6 * len(codecs) + 1.4))
    im = ax.imshow(M, aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(probes)))
    ax.set_xticklabels(probes, rotation=30, ha="right")
    ax.set_yticks(range(len(codecs)))
    ax.set_yticklabels(codecs)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="white" if M[i, j] < 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="probe accuracy")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path
