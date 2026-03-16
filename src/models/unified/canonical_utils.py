from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class CanonicalModelMetadata:
    row_name: str
    model_name: str
    sharing_regime: str
    total_parameter_count: int
    shared_parameter_count: int
    private_parameter_count: int
    has_acoustic_latent: bool


def count_parameters(module: nn.Module) -> int:
    return sum(int(parameter.numel()) for parameter in module.parameters())


def count_parameters_in_modules(modules: Iterable[nn.Module]) -> int:
    return sum(count_parameters(module) for module in modules)


def build_model_metadata(
    *,
    row_name: str,
    model_name: str,
    sharing_regime: str,
    shared_modules: Iterable[nn.Module],
    private_modules: Iterable[nn.Module],
    has_acoustic_latent: bool,
) -> CanonicalModelMetadata:
    shared_parameter_count = count_parameters_in_modules(shared_modules)
    private_parameter_count = count_parameters_in_modules(private_modules)
    return CanonicalModelMetadata(
        row_name=row_name,
        model_name=model_name,
        sharing_regime=sharing_regime,
        total_parameter_count=shared_parameter_count + private_parameter_count,
        shared_parameter_count=shared_parameter_count,
        private_parameter_count=private_parameter_count,
        has_acoustic_latent=has_acoustic_latent,
    )


def lengths_to_padding_mask(lengths: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    target_length = int(lengths.max().item()) if max_length is None else int(max_length)
    steps = torch.arange(target_length, device=lengths.device).unsqueeze(0)
    return steps >= lengths.unsqueeze(1)


def masked_mean(sequence: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    valid_mask = ~lengths_to_padding_mask(lengths, max_length=sequence.shape[1])
    masked_sequence = sequence * valid_mask.unsqueeze(-1)
    denominator = valid_mask.sum(dim=1, keepdim=True).clamp_min(1)
    return masked_sequence.sum(dim=1) / denominator


def infer_speech_feature_lengths(
    audio_lens: torch.Tensor,
    hop_length: int,
    max_length: int | None = None,
) -> torch.Tensor:
    feature_lens = torch.div(audio_lens, hop_length, rounding_mode="floor") + 1
    if max_length is not None:
        feature_lens = feature_lens.clamp(max=int(max_length))
    return feature_lens
