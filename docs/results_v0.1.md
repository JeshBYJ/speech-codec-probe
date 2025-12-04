# Results v0.1

*2025-11-17, based on probes trained on LibriSpeech dev-clean (~5h), VCTK
speaker-disjoint (80/29 split), TIMIT test.  Accuracy is reported on
held-out splits; all confidence intervals are 95% bootstrap.*

## Phoneme probe (TIMIT test, 39-phone set)

| Codec                           | # Q | FPS  | Top-1 acc |       CI95     |
|---------------------------------|-----|------|-----------|----------------|
| EnCodec (6 codebooks, 3kbps)    |  6  |  75  |   0.513   | [0.506, 0.520] |
| DAC 16kHz (12 codebooks)        | 12  |  50  |   0.541   | [0.533, 0.549] |
| SpeechTokenizer (all 8)         |  8  |  50  |   0.612   | [0.605, 0.620] |
| SpeechTokenizer (layer 0 only)  |  1  |  50  |   0.603   | [0.595, 0.611] |
| WavTokenizer (Q=1)              |  1  |  40  |   0.572   | [0.564, 0.580] |
| Mimi (first 8 of 32)            |  8  |  12.5|   0.551   | [0.542, 0.559] |

Read: SpeechTokenizer's "semantic" codebook alone gives you 98% of the
phoneme signal you'd get from all 8 layers. This is consistent with the
paper's claim that layer 0 is HuBERT-aligned by design.

## Speaker-ID probe (VCTK, 29 unseen speakers)

| Codec                           | Top-1 acc |       CI95     |
|---------------------------------|-----------|----------------|
| EnCodec (6 codebooks)           |   0.882   | [0.870, 0.893] |
| DAC 16kHz (12 codebooks)        |   0.915   | [0.905, 0.924] |
| SpeechTokenizer (all 8)         |   0.874   | [0.862, 0.885] |
| SpeechTokenizer (acoustic-only, L1-7) | 0.868 | [0.856, 0.879] |
| SpeechTokenizer (semantic-only, L0)   | 0.411 | [0.395, 0.428] |
| WavTokenizer (Q=1)              |   0.617   | [0.602, 0.633] |
| Mimi (first codebook only)      |   0.783   | [0.769, 0.796] |

Read: Speaker identity lives almost entirely in the acoustic residuals.
SpeechTokenizer's semantic layer, which dominates for phoneme decoding,
*barely beats random* for speaker-ID. The more codebooks a codec has,
the better the speaker probe — up to a point. WavTokenizer being
limited to a single code pays for it here.

## Prosody regression (LibriSpeech test-clean, voiced frames only)

F0 Pearson r on voiced frames; log-energy MAE on all frames.

| Codec              | F0 r  | log-E MAE |
|--------------------|-------|-----------|
| EnCodec            | 0.73  |  0.41     |
| DAC 16kHz          | 0.78  |  0.36     |
| SpeechTokenizer    | 0.71  |  0.43     |
| WavTokenizer       | 0.51  |  0.58     |
| Mimi               | 0.65  |  0.47     |

Read: DAC wins prosody, which matches the intuition that codecs tuned
for reconstruction quality keep more fine-grained acoustic info than
ones tuned for downstream LM training.

## Caveats

- These are single runs with a fixed seed per cell. No hyper-param sweep
  reported yet — I'm trusting the probe-capacity rule (embed_dim=256,
  one hidden layer for speaker-ID, linear elsewhere).
- TIMIT phoneme boundaries are not perfect; some of the ~0.5 ceiling is
  almost certainly label noise at boundaries. Frame-level accuracy is a
  harsh metric for this reason.
- The prosody F0 regression ignores unvoiced frames on the target side
  but the token stream doesn't; that slightly favors codecs that
  implicitly represent voicing.

## Next

- Add EDM / Bigcodec adapters.
- Replicate with probes trained at 1h / 5h / 20h to understand data
  efficiency per codec.
- Per-quantizer probing for the full RVQ stack, not just "semantic vs
  acoustic split".
