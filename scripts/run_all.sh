#!/usr/bin/env bash
# End-to-end: build manifest -> extract tokens -> train probes -> eval -> heatmap.
# Run from project root.
set -euo pipefail

LIBRISPEECH=${LIBRISPEECH:-data/LibriSpeech}
VCTK=${VCTK:-data/VCTK-Corpus-0.92}
TIMIT=${TIMIT:-data/TIMIT}

# Codecs to compare. Disable any you don't have weights for.
CODECS=(encodec dac speechtokenizer wavtokenizer mimi)
PROBES=(phoneme speaker prosody)

mkdir -p cache manifests runs figs

# ---- Manifests ----
python scripts/build_manifest.py --corpus librispeech --root "$LIBRISPEECH" --split dev-clean  > manifests/ls_dev_clean.tsv
python scripts/build_manifest.py --corpus librispeech --root "$LIBRISPEECH" --split test-clean > manifests/ls_test_clean.tsv
python scripts/build_manifest.py --corpus vctk        --root "$VCTK"        --split train      > manifests/vctk_train.tsv
python scripts/build_manifest.py --corpus vctk        --root "$VCTK"        --split test       > manifests/vctk_test.tsv
python scripts/build_manifest.py --corpus timit       --root "$TIMIT"       --split test       > manifests/timit_test.tsv

# ---- Extract tokens per codec ----
for C in "${CODECS[@]}"; do
  for M in ls_dev_clean ls_test_clean vctk_train vctk_test timit_test; do
    python -m codecprobe.cli extract \
      --codec_config "configs/codecs/${C}.yaml" \
      --manifest "manifests/${M}.tsv" \
      --out_dir "cache/${C}/${M}"
  done
done

# ---- Train + eval each probe per codec ----
for C in "${CODECS[@]}"; do
  for P in "${PROBES[@]}"; do
    OUT="runs/${C}_${P}"
    python -m codecprobe.cli train \
      --probe_config "configs/probes/${P}.yaml" \
      --tokens_dir "cache/${C}/ls_dev_clean" \
      --labels_dir "cache/labels/${P}/ls_dev_clean" \
      --out "$OUT"
    python -m codecprobe.cli eval --run_dir "$OUT" --eval_set ls_test_clean
  done
done

# ---- Final heatmap ----
python -m codecprobe.cli viz --results_dir runs --out figs/heatmap.png
