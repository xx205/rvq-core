import torch
import torch.nn as nn
import torch.nn.functional as F
from .signal import stft_with_reflect


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, scales=None):
        super().__init__()
        if scales is None:
            scales = [
                {"n_fft": 512, "hop_length": 128, "win_length": 512, "weight": 1.0},
                {"n_fft": 1024, "hop_length": 256, "win_length": 1024, "weight": 1.0},
                {"n_fft": 2048, "hop_length": 512, "win_length": 2048, "weight": 1.0},
            ]
        self.scales = scales
        for scale in scales:
            window = torch.hann_window(scale["win_length"]) 
            self.register_buffer(f'window_{scale["win_length"]}', window)

    def _get_window(self, win_length):
        return getattr(self, f"window_{win_length}")

    def forward(self, x, y):
        losses = []
        for scale in self.scales:
            n_fft = scale["n_fft"]; hop = scale["hop_length"]; win = scale["win_length"]; w = self._get_window(win)
            x_spec = stft_with_reflect(x, n_fft, hop, win, w)
            y_spec = stft_with_reflect(y, n_fft, hop, win, w)
            eps = 1e-5
            x_spec = torch.log(x_spec + eps)
            y_spec = torch.log(y_spec + eps)
            losses.append(scale.get("weight", 1.0) * F.mse_loss(y_spec, x_spec))
        return sum(losses) / len(losses)

