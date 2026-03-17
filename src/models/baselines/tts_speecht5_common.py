from __future__ import annotations

import torch


def lengths_to_attention_mask(lengths: torch.Tensor, *, max_length: int) -> torch.Tensor:
    positions = torch.arange(max_length, device=lengths.device).unsqueeze(0)
    return (positions < lengths.unsqueeze(1)).long()


def mask_spectrogram_labels(mel: torch.Tensor, mel_lens: torch.Tensor) -> torch.Tensor:
    labels = mel.clone()
    positions = torch.arange(labels.shape[1], device=labels.device).unsqueeze(0)
    padding_mask = positions >= mel_lens.unsqueeze(1)
    labels[padding_mask] = -100.0
    return labels
