from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from src.data.batch_types import ASRBatch
from src.models.unified.canonical_utils import build_model_metadata
from src.models.unified.factorized_baseline import FactorizedBaselineModel
from src.models.unified.full_shared_baseline import FullSharedBaselineModel


def _empty_text_fields(batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((batch_size, 0), dtype=torch.long, device=device),
        torch.zeros((batch_size,), dtype=torch.long, device=device),
    )


def _wrap_asr_batch(
    *,
    audio: torch.Tensor,
    audio_lens: torch.Tensor,
    texts: list[str] | None,
) -> ASRBatch:
    text_tokens, text_lens = _empty_text_fields(int(audio.shape[0]), audio.device)
    return ASRBatch(
        audio=audio,
        audio_lens=audio_lens,
        text_tokens=text_tokens,
        text_lens=text_lens,
        texts=texts,
    )


def _build_full_shared_asr_family_model(**kwargs) -> FullSharedBaselineModel:
    return FullSharedBaselineModel(**kwargs)


def _build_factorized_asr_family_model(**kwargs) -> FactorizedBaselineModel:
    return FactorizedBaselineModel(**kwargs)


class _ASRFamilyControlBase(nn.Module):
    uses_native_train_loss = True
    uses_processor_texts = True
    uses_generate_transcription = True
    uses_warmstart_pretrained_backbone = True

    def __init__(self, *, family_model: nn.Module, frozen_prefixes: tuple[str, ...], row_name: str) -> None:
        super().__init__()
        self.family_model = family_model
        self.sample_rate_hz = int(getattr(family_model, "sample_rate_hz"))
        self.max_generation_length = int(getattr(family_model, "asr_max_generation_length"))
        self.processor = getattr(family_model, "asr_processor")
        self._freeze_unused_parameters(frozen_prefixes)
        metadata = getattr(family_model, "metadata", None)
        if metadata is None:
            self.metadata = build_model_metadata(
                row_name=row_name,
                model_name=row_name,
                sharing_regime=row_name,
                shared_modules=(),
                private_modules=(self.family_model,),
                has_acoustic_latent=False,
            )
        else:
            self.metadata = replace(
                metadata,
                row_name=row_name,
                model_name=row_name,
                sharing_regime=row_name,
            )

    def _freeze_unused_parameters(self, prefixes: tuple[str, ...]) -> None:
        if not prefixes:
            return
        for name, parameter in self.named_parameters():
            if any(name.startswith(prefix) for prefix in prefixes):
                parameter.requires_grad_(False)

    def forward(
        self,
        *,
        audio: torch.Tensor,
        audio_lens: torch.Tensor,
        texts: list[str] | None,
    ) -> dict[str, torch.Tensor]:
        return self.family_model.forward_asr(
            _wrap_asr_batch(audio=audio, audio_lens=audio_lens, texts=texts),
        )

    def generate(
        self,
        *,
        audio: torch.Tensor,
        audio_lens: torch.Tensor,
        num_beams: int,
        max_length: int | None = None,
    ) -> dict[str, list[str] | torch.Tensor]:
        return self.family_model.generate_asr(
            _wrap_asr_batch(audio=audio, audio_lens=audio_lens, texts=None),
            num_beams=num_beams,
            max_length=max_length,
        )


class FullSharedASRControlModel(_ASRFamilyControlBase):
    def __init__(
        self,
        *,
        freeze_unused_tts_modules: bool = True,
        **kwargs,
    ) -> None:
        family_model = _build_full_shared_asr_family_model(**kwargs)
        frozen_prefixes = ()
        if freeze_unused_tts_modules:
            frozen_prefixes = (
                "family_model.tts_model.speecht5.encoder.prenet",
                "family_model.tts_model.speecht5.decoder.prenet",
                "family_model.tts_model.speech_decoder_postnet",
                "family_model.tts_speaker_embedding",
                "family_model.tts_speaker_embedding_projection",
            )
        super().__init__(
            family_model=family_model,
            frozen_prefixes=frozen_prefixes,
            row_name="full_shared_asr_control",
        )


class FactorizedASRControlModel(_ASRFamilyControlBase):
    def __init__(
        self,
        *,
        freeze_unused_tts_modules: bool = True,
        **kwargs,
    ) -> None:
        family_model = _build_factorized_asr_family_model(**kwargs)
        frozen_prefixes = ()
        if freeze_unused_tts_modules:
            frozen_prefixes = (
                "family_model.tts_private_decoder_suffix",
                "family_model.tts_model.speecht5.encoder.prenet",
                "family_model.tts_model.speecht5.decoder.prenet",
                "family_model.tts_model.speech_decoder_postnet",
                "family_model.tts_speaker_embedding",
                "family_model.tts_speaker_embedding_projection",
            )
        super().__init__(
            family_model=family_model,
            frozen_prefixes=frozen_prefixes,
            row_name="factorized_asr_control",
        )
