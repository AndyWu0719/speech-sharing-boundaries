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


def prepare_speecht5_spectrogram_labels(
    mel: torch.Tensor,
    mel_lens: torch.Tensor,
    *,
    reduction_factor: int,
) -> torch.Tensor:
    labels = mask_spectrogram_labels(mel, mel_lens)
    if reduction_factor <= 1:
        return labels
    frame_remainder = labels.shape[1] % reduction_factor
    if frame_remainder == 0:
        return labels
    pad_frames = reduction_factor - frame_remainder
    pad = labels.new_full((labels.shape[0], pad_frames, labels.shape[2]), -100.0)
    return torch.cat([labels, pad], dim=1)
