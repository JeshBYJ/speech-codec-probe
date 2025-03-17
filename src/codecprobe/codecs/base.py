"""Base interface that every codec wrapper implements.

All wrappers produce the same shape of output:
    tokens: LongTensor of shape (B, Q, T)   -- Q = num RVQ layers
    frames_per_sec: float                    -- token rate in Hz
"""
import torch


class Codec:
    name: str = "abstract"
    sample_rate: int = 16000
    num_quantizers: int = 1
    frames_per_sec: float = 50.0

    def __init__(self, device: str = "cpu"):
        self.device = device

    def encode(self, wav: torch.Tensor) -> torch.LongTensor:
        """wav: (B, T_samples) float32 -> tokens (B, Q, T_frames)"""
        raise NotImplementedError

    def decode(self, tokens: torch.LongTensor) -> torch.Tensor:
        """tokens (B, Q, T) -> reconstructed wav (B, T_samples)"""
        raise NotImplementedError

    @torch.inference_mode()
    def tokenize(self, wav):
        # convenience - same as encode but always no-grad
        return self.encode(wav)
