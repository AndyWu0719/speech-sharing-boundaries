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
    texts: list[str] | None = None

    def __post_init__(self) -> None:
        if self.texts is not None and len(self.texts) != int(self.audio.shape[0]):
            raise ValueError("texts must align with the ASR batch dimension when provided")


@dataclass(slots=True)
class TTSBatch:
    """v1 TTS contract: reference conditioning may use ref_audio or ref_mel, but not both."""

    text_tokens: Tensor
    text_lens: Tensor
    mel: Tensor
    mel_lens: Tensor
    speaker_id: Tensor
    speaker_embedding: Tensor | None = None
    texts: list[str] | None = None
    ref_audio: Tensor | None = None
    ref_audio_lens: Tensor | None = None
    ref_mel: Tensor | None = None
    ref_mel_lens: Tensor | None = None

    def __post_init__(self) -> None:
        if self.texts is not None and len(self.texts) != int(self.text_tokens.shape[0]):
            raise ValueError("texts must align with the TTS batch dimension when provided")
        if self.ref_audio is not None and self.ref_mel is not None:
            raise ValueError("exactly one of ref_audio or ref_mel may be provided")
        if self.ref_audio is not None and self.ref_audio_lens is None:
            raise ValueError("ref_audio_lens must be provided when ref_audio is present")
        if self.ref_mel is not None and self.ref_mel_lens is None:
            raise ValueError("ref_mel_lens must be provided when ref_mel is present")
        if self.speaker_embedding is not None and int(self.speaker_embedding.shape[0]) != int(self.text_tokens.shape[0]):
            raise ValueError("speaker_embedding must align with the TTS batch dimension when provided")


@dataclass(slots=True)
class UnifiedStepOutput:
    losses: dict[str, float]
    metrics: dict[str, float]
    artifacts: dict[str, Any] = field(default_factory=dict)
