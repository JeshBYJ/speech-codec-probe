# Adding a new probe

The probe design is intentionally boring: embed tokens per codebook, sum
them up, feed through a linear head. This is so that when a codec looks
good on some task, the credit goes to the codec and not to a fancy probe.

## Steps

1. Create a file under `src/codecprobe/probes/your_probe.py`. Subclass
   either `LinearProbe` (frame-level classification) or write your own
   `nn.Module` using `TokenEmbedder` as the first layer.

2. Implement a `compute_loss(self, tokens, targets, mask=None)` method
   that returns `(loss, stats_dict)`. `stats_dict` should include at
   least `{"loss": float}`; add whatever you want logged (accuracy,
   Pearson r, etc.).

3. Add a config under `configs/probes/your_probe.yaml`:

```yaml
probe: your_probe
embed_dim: 256
dropout: 0.1
epochs: 15
lr: 1.0e-3
batch_size: 32
eval_sets: ["librispeech_dev_clean"]
```

4. Register the probe in `src/codecprobe/train.py` and
   `scripts/train_probe.py` under the `PROBES` dict.

## Guidelines

- **Keep capacity small.** `embed_dim=256`, one hidden layer at most.
  The whole point is to measure the codec, not the probe.
- **Be explicit about the data split.** If your task has speakers
  (speaker-ID), use speaker-disjoint splits. If it has text (phoneme),
  use chapter/book-disjoint splits on LibriSpeech.
- **Use `mask` for variable-length inputs.** Frame-level losses should
  ignore padded frames. Utterance-level losses should not — pooling
  with lengths is enough.
- **Report at least two metrics.** Accuracy alone hides class imbalance.
  For classification, also report macro-F1 or UAR. For regression,
  pair MSE with Pearson r.
