"""Evaluate a trained probe. Reports accuracy, macro-F1, UAR, and CI95."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix


def _bootstrap_ci(preds: np.ndarray, labels: np.ndarray, n_boot: int = 1000, seed: int = 1):
    rng = np.random.default_rng(seed)
    accs = []
    n = len(preds)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        accs.append((preds[idx] == labels[idx]).mean())
    accs = np.asarray(accs)
    return accs.mean(), np.percentile(accs, 2.5), np.percentile(accs, 97.5)


def _uar(preds: np.ndarray, labels: np.ndarray) -> float:
    """Unweighted Average Recall — per-class recall averaged uniformly."""
    cm = confusion_matrix(labels, preds)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.diag(cm) / cm.sum(axis=1).clip(min=1)
    return float(np.mean(recall))


def evaluate(run_dir: Path, eval_set: str) -> dict:
    run_dir = Path(run_dir)
    probe_ckpt = torch.load(run_dir / "probe.pt", map_location="cpu")
    preds_path = run_dir / f"preds_{eval_set}.npz"
    if not preds_path.exists():
        raise FileNotFoundError(f"expected {preds_path} — run inference first")

    d = np.load(preds_path)
    preds, labels = d["preds"], d["labels"]

    acc = float((preds == labels).mean())
    f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    uar = _uar(preds, labels)
    acc_mean, lo, hi = _bootstrap_ci(preds, labels)

    out = {
        "eval_set": eval_set,
        "n": int(len(preds)),
        "acc": acc,
        "acc_bootstrap": acc_mean,
        "acc_ci95": [lo, hi],
        "macro_f1": f1,
        "uar": uar,
    }
    (run_dir / f"result_{eval_set}.json").write_text(json.dumps(out, indent=2))
    return out
