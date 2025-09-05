# Adding a new codec

To plug in a new codec (e.g. `YourCodec`), do two things:

1. Add a wrapper under `src/codecprobe/codecs/yourcodec_wrapper.py`. It should
   subclass `codecprobe.codecs.base.Codec` and implement `encode` and
   `decode`. The important contract is:

       encode(wav: (B, T), src_sr: int) -> LongTensor (B, Q, T_frames)
       decode(tokens: (B, Q, T_frames))  -> wav (B, T)

   The sample rate and frame rate attributes are used downstream by the
   extraction loop to align tokens to targets, so set them correctly.

2. Add a YAML config under `configs/codecs/yourcodec.yaml`. It's a thin
   metadata file; `class_path` gets imported at load time:

```yaml
name: yourcodec
class_path: codecprobe.codecs.yourcodec_wrapper.YourCodec
sample_rate: 16000
frames_per_sec: 50.0
num_quantizers: 4
codebook_size: 1024
args:
  ckpt_path: ckpts/yourcodec/ckpt.pt
```

That's it. You can now run:

```bash
codecprobe extract --codec_config configs/codecs/yourcodec.yaml --manifest ... --out_dir cache/yourcodec/ls-100
```

## Things to double-check

- **Frame alignment.** If `frames_per_sec` is off, forced-alignment targets
  won't match the token stream. Sanity check: a 1.00 s clip should produce
  `round(fps)` frames.
- **Causal vs non-causal.** If your codec uses a streaming encoder, make sure
  the tokens are still positional-aligned with the audio (the prosody probe
  especially is sensitive to this).
- **Multiple codebooks.** If you have RVQ, expose them separately in the
  `(B, Q, T)` shape; probing-per-codebook expects Q > 1.
