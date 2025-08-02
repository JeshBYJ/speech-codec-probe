"""Train a linear probe on cached codec tokens."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .probes.base import ProbeConfig
from .probes.phoneme import PhonemeProbe, NUM_PHONES
from .probes.speaker import SpeakerProbe
from .probes.prosody import ProsodyProbe


class TokenFolderDataset(Dataset):
    """Reads all .npz from tokens_dir, pairs each with label from labels_dir.

    Both dirs are keyed by utterance id.
    """

    def __init__(self, tokens_dir: Path, labels_dir: Path):
        self.tokens_dir = Path(tokens_dir)
        self.labels_dir = Path(labels_dir)
        self.ids = sorted(p.stem for p in self.tokens_dir.glob("*.npz"))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        uid = self.ids[i]
        t = np.load(self.tokens_dir / f"{uid}.npz")["tokens"].astype(np.int64)
        y = np.load(self.labels_dir / f"{uid}.npz")["labels"]
        return torch.from_numpy(t), torch.from_numpy(y)


def _collate_frame(batch):
    """Pad to longest frame in batch, return lengths + mask."""
    toks, labels = zip(*batch)
    Q = toks[0].shape[0]
    lens = torch.tensor([t.shape[-1] for t in toks])
    T = int(lens.max())
    tok_pad = torch.zeros(len(toks), Q, T, dtype=torch.long)
    lab_pad = torch.full((len(toks), T), -100, dtype=labels[0].dtype)
    for i, (tk, lb) in enumerate(batch):
        tok_pad[i, :, : tk.shape[-1]] = tk
        lab_pad[i, : lb.shape[-1]] = lb[: tk.shape[-1]]
    mask = (torch.arange(T)[None, :] < lens[:, None])
    return tok_pad, lab_pad, lens, mask


def _collate_utt(batch):
    toks, labels = zip(*batch)
    Q = toks[0].shape[0]
    lens = torch.tensor([t.shape[-1] for t in toks])
    T = int(lens.max())
    tok_pad = torch.zeros(len(toks), Q, T, dtype=torch.long)
    y = torch.stack([l if l.ndim == 0 else l[0] for l in labels])
    return tok_pad, y, lens


PROBES = {
    "phoneme": (PhonemeProbe, _collate_frame, True),
    "speaker": (SpeakerProbe, _collate_utt, False),
    "prosody": (ProsodyProbe, _collate_frame, True),
}


def train_probe(cfg, tokens_dir: Path, labels_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    cls, collate, is_frame_level = PROBES[cfg.probe]
    pcfg = ProbeConfig(
        codebook_size=cfg.get("codebook_size", 1024),
        num_quantizers=cfg.get("num_quantizers", 8),
        embed_dim=cfg.embed_dim,
        num_classes=cfg.get("num_speakers", NUM_PHONES),
        dropout=cfg.dropout,
    )
    probe = cls(pcfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    probe.to(device)

    ds = TokenFolderDataset(tokens_dir, labels_dir)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                        collate_fn=collate, num_workers=2)

    opt = torch.optim.Adam(probe.parameters(), lr=cfg.lr,
                           weight_decay=cfg.get("weight_decay", 0.0))

    for epoch in range(cfg.epochs):
        probe.train()
        running = {}
        for batch in tqdm(loader, desc=f"epoch {epoch}"):
            if is_frame_level:
                tokens, targets, lens, mask = [b.to(device) for b in batch]
                loss, stats = probe.compute_loss(tokens, targets, mask)
            else:
                tokens, targets, lens = [b.to(device) for b in batch]
                loss, stats = probe.compute_loss(tokens, targets, lens)
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
        avg = {k: v / len(loader) for k, v in running.items()}
        print(f"epoch {epoch}: " + " ".join(f"{k}={v:.4f}" for k, v in avg.items()))

    torch.save({"state_dict": probe.state_dict(), "cfg": pcfg}, out_dir / "probe.pt")
