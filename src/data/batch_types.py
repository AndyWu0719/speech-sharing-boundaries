from dataclasses import dataclass, field
from typing import Any

import torch


Tensor = torch.Tensor


@dataclass(slots=True)
class ASRBatch:
    audio: Tensor
    audio_lens: Tensor
    text_tokens: Tensor
    text_lens: Tensor


@dataclass(slots=True)
class TTSBatch:
    """v1 TTS contract: reference conditioning may use ref_audio or ref_mel, but not both."""

    text_tokens: Tensor
    text_lens: Tensor
    mel: Tensor
    mel_lens: Tensor
    speaker_id: Tensor
    ref_audio: Tensor | None = None
    ref_mel: Tensor | None = None

    def __post_init__(self) -> None:
        if self.ref_audio is not None and self.ref_mel is not None:
            raise ValueError("exactly one of ref_audio or ref_mel may be provided")


@dataclass(slots=True)
class UnifiedStepOutput:
    losses: dict[str, float]
    metrics: dict[str, float]
    artifacts: dict[str, Any] = field(default_factory=dict)
