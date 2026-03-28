import torch

from codecprobe.probes.base import ProbeConfig, TokenEmbedder
from codecprobe.probes.phoneme import PhonemeProbe, NUM_PHONES
from codecprobe.probes.speaker import SpeakerProbe
from codecprobe.probes.prosody import ProsodyProbe


def _tokens(B=2, Q=4, T=17, vocab=1024):
    return torch.randint(0, vocab, (B, Q, T), dtype=torch.long)


def test_embedder_sum_shape():
    cfg = ProbeConfig(codebook_size=1024, num_quantizers=4, embed_dim=64)
    emb = TokenEmbedder(cfg, mode="sum")
    out = emb(_tokens())
    assert out.shape == (2, 17, 64)


def test_embedder_concat_shape():
    cfg = ProbeConfig(codebook_size=1024, num_quantizers=4, embed_dim=64)
    emb = TokenEmbedder(cfg, mode="concat")
    out = emb(_tokens())
    assert out.shape == (2, 17, 64)


def test_embedder_layer_subset():
    cfg = ProbeConfig(codebook_size=1024, num_quantizers=4, embed_dim=64)
    emb = TokenEmbedder(cfg, mode="sum", use_layers=[0, 2])
    out = emb(_tokens())
    assert out.shape == (2, 17, 64)


def test_phoneme_probe_loss():
    cfg = ProbeConfig(codebook_size=1024, num_quantizers=4, embed_dim=64,
                      num_classes=NUM_PHONES)
    probe = PhonemeProbe(cfg)
    tokens = _tokens(B=2, Q=4, T=10)
    targets = torch.randint(0, NUM_PHONES, (2, 10))
    loss, stats = probe.compute_loss(tokens, targets)
    assert torch.is_tensor(loss)
    assert 0.0 <= stats["acc"] <= 1.0


def test_speaker_probe_pooling():
    cfg = ProbeConfig(codebook_size=1024, num_quantizers=4, embed_dim=64,
                      num_classes=5)
    probe = SpeakerProbe(cfg)
    tokens = _tokens(B=3, Q=4, T=8)
    y = torch.randint(0, 5, (3,))
    lengths = torch.tensor([8, 5, 3])
    loss, stats = probe.compute_loss(tokens, y, lengths)
    assert torch.is_tensor(loss)


def test_prosody_probe_shape():
    cfg = ProbeConfig(codebook_size=1024, num_quantizers=4, embed_dim=64)
    probe = ProsodyProbe(cfg)
    tokens = _tokens(B=2, Q=4, T=6)
    target = torch.randn(2, 6, 2)
    loss, stats = probe.compute_loss(tokens, target)
    assert loss.item() > 0
