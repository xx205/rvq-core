import torch
import torch.nn.functional as F


def stft_with_reflect(x, n_fft, hop_length, win_length, window):
    if x.dim() == 3:
        x = x.squeeze(1)

    pad = int((n_fft - hop_length) // 2)
    x = F.pad(x, (pad, pad), mode='reflect')

    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window.to(x.device),
        center=False,
        normalized=False,
        onesided=True,
        return_complex=True,
    )

    spec = torch.abs(spec) ** 2
    return spec

