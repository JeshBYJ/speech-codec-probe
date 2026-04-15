# Speech-Codec-Probe 🎧

*What do neural speech codec tokens actually know?*

## The Problem

Discrete speech tokens from neural codecs (EnCodec, DAC, SpeechTokenizer,
WavTokenizer, Mimi, …) have become the currency of modern speech LLMs —
AudioLM, VALL-E, Moshi, LLaSA, and many more all train on these token
streams. But we treat these tokens as interchangeable even though we
actually know very little about what each codec puts *in* them.

Does a 75Hz EnCodec token at the 3rd RVQ layer know about pitch? Does a
single WavTokenizer code at 40Hz pack more phoneme information than 8
EnCodec codebooks? Can you recover speaker identity from just the
"semantic" codebook of SpeechTokenizer?

This repo tries to answer those questions by the only method I trust:
train a tiny linear probe, look at the numbers, move on.

## Our Approach

1. Wrap each codec behind the same interface: `encode(wav) -> (B, Q, T)`
   token tensor with a stable `frames_per_sec`.
2. For each codec, extract tokens on the same held-out data.
3. Train tiny probes — linear, frozen-embedding, no wizardry —  to predict
   **phoneme** (frame-level, TIMIT), **speaker identity** (utterance-level,
   VCTK w/ disjoint speakers), and **prosody** (frame-level F0 + energy,
   LibriSpeech).
4. Repeat per RVQ layer to see where each kind of info lives.

The goal is not to crown one codec but to *know what each one carries*,
so choosing a tokenizer for a downstream speech LLM is evidence-based
instead of vibes-based.

## Show Me

```bash
# 1. Build a manifest of your dev-clean split
python scripts/build_manifest.py \
    --corpus librispeech --root ~/data/LibriSpeech --split dev-clean \
    > manifests/ls_dev_clean.tsv

# 2. Extract tokens with EnCodec
python -m codecprobe.cli extract \
    --codec_config configs/codecs/encodec.yaml \
    --manifest manifests/ls_dev_clean.tsv \
    --out_dir cache/encodec/ls_dev_clean

# 3. Train a phoneme probe on those tokens
python -m codecprobe.cli train \
    --probe_config configs/probes/phoneme.yaml \
    --tokens_dir cache/encodec/ls_dev_clean \
    --labels_dir cache/labels/phoneme/ls_dev_clean \
    --out runs/encodec_phoneme

# 4. Evaluate + bootstrap CI
python -m codecprobe.cli eval --run_dir runs/encodec_phoneme --eval_set ls_test_clean
```

For the full sweep across all 5 codecs × 3 probes, just run
`scripts/run_all.sh`.

## Getting Started

```bash
git clone https://github.com/JeshBYJ/speech-codec-probe
cd speech-codec-probe
pip install -e .
# per-codec deps live in their own extras — install what you need:
pip install "speech-codec-probe[encodec,dac,speechtokenizer,wavtokenizer,mimi]"
```

You'll also want LibriSpeech / VCTK / TIMIT locally — we don't bundle any
corpus. Build a manifest with `scripts/build_manifest.py` and you're good
to go.

## How It Works

Three pieces:

**`codecprobe.codecs`** — thin wrappers that give every codec the same
contract. `Codec.encode(wav) -> (B, Q, T)`, and metadata like
`sample_rate`, `frames_per_sec`, `num_quantizers`, `codebook_size`. If
you want to add a codec, read `docs/adding_a_codec.md` — it's ~20 lines
of work.

**`codecprobe.probes`** — three small probes, each one a sum of
per-codebook embeddings (you can also switch to concat + linear-project,
or restrict to a subset of RVQ layers via `use_layers=[...]`). All
probes share a base class so training / eval is one loop.

**`codecprobe.extract`** — runs encoding over a manifest, caches npz per
utterance. Caching actually matters: extracting through Mimi on
LibriSpeech-100 is ~40 min on an A100 and you'll crash something.

## Results at a glance

From `docs/results_v0.1.md` — numbers are frame-level or utterance-level
accuracy depending on the task, all on held-out splits:

| Codec             | Phoneme ↑ | Speaker ↑ | F0 Pearson r ↑ |
|-------------------|-----------|-----------|----------------|
| EnCodec (6 cb)    |   0.513   |   0.882   |      0.73      |
| DAC 16kHz         |   0.541   | **0.915** |    **0.78**    |
| SpeechTokenizer   | **0.612** |   0.874   |      0.71      |
| WavTokenizer (Q=1)|   0.572   |   0.617   |      0.51      |
| Mimi (8 of 32 cb) |   0.551   |   0.783   |      0.65      |

Reading the rows: SpeechTokenizer's semantic-first design really does
push phoneme accuracy up, even though its per-layer split costs a bit on
speaker-ID. DAC, tuned for reconstruction fidelity, wins on the
prosody-heavy task. See the full doc for CI95 and per-layer breakdowns.

## A Note on Probe Capacity

Linear probes on discrete tokens have a well-known sharp edge: if your
probe is too big, you're no longer measuring the codec, you're measuring
what any parameterized function can squeeze out of an integer stream.
We stay small (`embed_dim=256`, one hidden layer for speaker ID only,
no attention) and report probe parameter counts in the results so the
comparison is apples to apples.

## What I'm Not Doing

- Not measuring reconstruction quality — there are better tools for that
  (ViSQOL, DNSMOS, etc.).
- Not claiming any of the codecs are "best" for downstream speech LLMs.
  The probe numbers are a lens, not a ranking.
- Not comparing tokens to continuous features. That's in the original
  codec papers already.

## Status

Experimental. Works on my machine. Early results are in
`docs/results_v0.1.md` (spoiler: the semantic layer of SpeechTokenizer
really does carry most of the phoneme signal, and Mimi's first codebook
is surprisingly strong for speaker ID).

## Citation

If this happens to be useful in your paper:

```bibtex
@software{speechcodecprobe,
  author = {姩菡},
  title  = {speech-codec-probe: probing neural speech codec tokens},
  year   = {2026},
  url    = {https://github.com/JeshBYJ/speech-codec-probe}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
