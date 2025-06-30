"""Unified CLI: `codecprobe extract|train|eval|viz`."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from omegaconf import OmegaConf


def _import(path: str):
    mod, _, cls = path.rpartition(".")
    return getattr(importlib.import_module(mod), cls)


def _load_codec(codec_cfg_path: Path, device: str):
    cfg = OmegaConf.load(codec_cfg_path)
    cls = _import(cfg.class_path)
    return cls(**(cfg.get("args") or {}), device=device)


def cmd_extract(args):
    from codecprobe.extract import extract_tokens  # lazy

    codec = _load_codec(args.codec_config, device=args.device)
    extract_tokens(codec, args.manifest, args.out_dir, batch_size=args.batch_size)


def cmd_train(args):
    from codecprobe.train import train_probe

    probe_cfg = OmegaConf.load(args.probe_config)
    train_probe(probe_cfg, args.tokens_dir, args.labels_dir, args.out)


def cmd_eval(args):
    from codecprobe.evaluate import evaluate

    evaluate(args.run_dir, args.eval_set)


def cmd_viz(args):
    from codecprobe.viz import plot_heatmap

    plot_heatmap(args.results_dir, args.out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="codecprobe")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract", help="Extract tokens from a corpus")
    pe.add_argument("--codec_config", type=Path, required=True)
    pe.add_argument("--manifest", type=Path, required=True)
    pe.add_argument("--out_dir", type=Path, required=True)
    pe.add_argument("--batch_size", type=int, default=4)
    pe.add_argument("--device", default="cuda")
    pe.set_defaults(func=cmd_extract)

    pt = sub.add_parser("train", help="Train a probe on extracted tokens")
    pt.add_argument("--probe_config", type=Path, required=True)
    pt.add_argument("--tokens_dir", type=Path, required=True)
    pt.add_argument("--labels_dir", type=Path, required=True)
    pt.add_argument("--out", type=Path, default=Path("runs/probe"))
    pt.set_defaults(func=cmd_train)

    pv = sub.add_parser("eval", help="Evaluate a trained probe")
    pv.add_argument("--run_dir", type=Path, required=True)
    pv.add_argument("--eval_set", required=True)
    pv.set_defaults(func=cmd_eval)

    pz = sub.add_parser("viz", help="Plot heatmaps from a results dir")
    pz.add_argument("--results_dir", type=Path, required=True)
    pz.add_argument("--out", type=Path, default=Path("figs/heatmap.png"))
    pz.set_defaults(func=cmd_viz)

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
