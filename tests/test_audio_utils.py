import math

import torch

from codecprobe.utils.audio import chunk_waveform, pad_to_multiple, samples_to_frames


def test_chunk_short():
    wav = torch.randn(1000)
    chunks = list(chunk_waveform(wav, chunk_size=2000))
    assert len(chunks) == 1
    assert chunks[0].shape[-1] == 1000


def test_chunk_exact():
    wav = torch.randn(4000)
    chunks = list(chunk_waveform(wav, chunk_size=1000))
    assert len(chunks) == 4
    for c in chunks:
        assert c.shape[-1] == 1000


def test_chunk_partial_last():
    wav = torch.randn(4500)
    chunks = list(chunk_waveform(wav, chunk_size=1000))
    assert len(chunks) == 5
    assert chunks[-1].shape[-1] == 500


def test_pad_to_multiple_noop():
    wav = torch.randn(1024)
    out = pad_to_multiple(wav, 256)
    assert out.shape[-1] == 1024


def test_pad_to_multiple():
    wav = torch.randn(1000)
    out = pad_to_multiple(wav, 256)
    assert out.shape[-1] == 1024
    assert (out[1000:] == 0).all()


def test_samples_to_frames_round():
    # 1.0 second at 16kHz at 50Hz frame rate = 50 frames
    assert samples_to_frames(16000, 16000, 50.0) == 50
    # 0.02s = 1 frame; on the boundary, round up not down
    assert samples_to_frames(320, 16000, 50.0) == 1
