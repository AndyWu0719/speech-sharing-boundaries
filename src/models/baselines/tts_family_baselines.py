from __future__ import annotations

from dataclasses import is_dataclass, replace
import math

import torch
from torch import nn

from src.models.baselines.speaker_embeddings import resolve_speaker_embeddings
from src.models.baselines.tts_speecht5_common import prepare_speecht5_spectrogram_labels
from src.models.unified.canonical_utils import build_model_metadata
from src.models.unified.factorized_baseline import FactorizedBaselineModel
from src.models.unified.full_shared_baseline import FullSharedBaselineModel


def _build_full_shared_family_model(**kwargs) -> FullSharedBaselineModel:
    return FullSharedBaselineModel(**kwargs)


def _build_factorized_family_model(**kwargs) -> FactorizedBaselineModel:
    return FactorizedBaselineModel(**kwargs)


class _TTSFamilyBaselineBase(nn.Module):
    uses_native_train_loss = True
    uses_processor_texts = True
    uses_warmstart_pretrained_backbone = True
    uses_continuous_speaker_conditioning = True

    def __init__(
        self,
        *,
        tts_model: nn.Module,
        tts_processor,
        sample_rate_hz: int,
        speaker_embedding_backend: str,
        stop_threshold: float,
        minlenratio: float,
        maxlenratio: float,
        max_speech_positions: int,
        row_name: str,
        metadata_shared_modules: tuple[nn.Module, ...],
        metadata_private_modules: tuple[nn.Module, ...],
    ) -> None:
        super().__init__()
        self.sample_rate_hz = int(sample_rate_hz)
        self.speaker_embedding_backend = str(speaker_embedding_backend)
        self.stop_threshold = float(stop_threshold)
        self.minlenratio = float(minlenratio)
        self.maxlenratio = float(maxlenratio)
        self.max_speech_positions = int(max_speech_positions)
        self.tts_model = tts_model
        self.processor = tts_processor
        self.metadata = build_model_metadata(
            row_name=row_name,
            model_name=row_name,
            sharing_regime=row_name,
            shared_modules=metadata_shared_modules,
            private_modules=metadata_private_modules,
            has_acoustic_latent=False,
        )

    def _encode_texts(self, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        if not texts:
            raise ValueError("TTS family baseline requires non-empty raw texts")
        encoded = self.processor(text=texts, return_tensors="pt", padding=True)
        return {
            "input_ids": encoded["input_ids"].to(device),
            "attention_mask": encoded["attention_mask"].to(device),
        }

    def _resolve_speaker_embeddings(
        self,
        *,
        speaker_embedding: torch.Tensor | None,
        ref_audio: torch.Tensor | None,
        ref_audio_lens: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        if speaker_embedding is None and ref_audio is None:
            raise ValueError(
                f"{type(self).__name__} requires ref_audio or cached speaker_embedding for continuous speaker conditioning"
            )
        return resolve_speaker_embeddings(
            speaker_embedding=speaker_embedding,
            ref_audio=ref_audio,
            ref_audio_lens=ref_audio_lens,
            sample_rate_hz=self.sample_rate_hz,
            backend_name=self.speaker_embedding_backend,
            target_dim=int(self.tts_model.config.speaker_embedding_dim),
            device=device,
        )

    def _resolve_generate_length_controls(self, *, text_sequence_length: int, max_frames: int | None) -> tuple[int, float, float]:
        frame_cap = self.max_speech_positions if max_frames is None else min(int(max_frames), self.max_speech_positions)
        if frame_cap <= 0:
            raise ValueError("TTS family baseline generate requires a positive frame cap")
        reduction_factor = int(self.tts_model.config.reduction_factor)
        decoder_step_cap = max(1, math.ceil(frame_cap / reduction_factor))
        effective_maxlenratio = min(
            float(self.maxlenratio),
            (decoder_step_cap * reduction_factor) / max(int(text_sequence_length), 1),
        )
        effective_minlenratio = min(float(self.minlenratio), effective_maxlenratio)
        return frame_cap, effective_minlenratio, effective_maxlenratio

    def forward(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        mel_lens: torch.Tensor | None,
        speaker_id: torch.Tensor,
        texts: list[str] | None = None,
        speaker_embedding: torch.Tensor | None = None,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        mel: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del text_tokens, text_lens, speaker_id, ref_mel, ref_mel_lens
        if texts is None:
            raise ValueError(f"{type(self).__name__} requires raw texts from TTSCollator")
        if mel is None or mel_lens is None:
            raise ValueError(f"{type(self).__name__} forward requires mel and mel_lens")
        device = mel.device
        encoded = self._encode_texts(texts, device)
        outputs = self.tts_model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            speaker_embeddings=self._resolve_speaker_embeddings(
                speaker_embedding=speaker_embedding,
                ref_audio=ref_audio,
                ref_audio_lens=ref_audio_lens,
                device=device,
            ),
            labels=prepare_speecht5_spectrogram_labels(
                mel,
                mel_lens,
                reduction_factor=int(self.tts_model.config.reduction_factor),
            ),
            return_dict=True,
        )
        return {
            "mel": outputs.spectrogram[:, : mel.shape[1], :],
            "loss": outputs.loss if outputs.loss is not None else torch.zeros((), device=device),
        }

    def generate(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        speaker_id: torch.Tensor,
        texts: list[str] | None = None,
        speaker_embedding: torch.Tensor | None = None,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        max_frames: int | None = None,
    ) -> dict[str, torch.Tensor]:
        del text_tokens, text_lens, speaker_id, ref_mel, ref_mel_lens
        if texts is None:
            raise ValueError(f"{type(self).__name__} generate requires raw texts from TTSCollator")
        device = ref_audio.device if ref_audio is not None else (speaker_embedding.device if speaker_embedding is not None else torch.device("cpu"))
        encoded = self._encode_texts(texts, device)
        frame_cap, effective_minlenratio, effective_maxlenratio = self._resolve_generate_length_controls(
            text_sequence_length=encoded["input_ids"].shape[1],
            max_frames=max_frames,
        )
        spectrograms, lengths = self.tts_model.generate(
            encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            speaker_embeddings=self._resolve_speaker_embeddings(
                speaker_embedding=speaker_embedding,
                ref_audio=ref_audio,
                ref_audio_lens=ref_audio_lens,
                device=device,
            ),
            threshold=self.stop_threshold,
            minlenratio=effective_minlenratio,
            maxlenratio=effective_maxlenratio,
            return_output_lengths=True,
        )
        predicted_mel_lens = torch.tensor(lengths, dtype=torch.long, device=device)
        spectrograms = spectrograms[:, :frame_cap, :]
        predicted_mel_lens = predicted_mel_lens.clamp_max(frame_cap)
        return {"mel": spectrograms, "predicted_mel_lens": predicted_mel_lens}


class FullSharedTTSFamilyBaselineModel(_TTSFamilyBaselineBase):
    def __init__(self, **kwargs) -> None:
        family_model = _build_full_shared_family_model(**kwargs)
        self.official_base_artifact_metadata = getattr(family_model, "official_base_artifact_metadata", None)
        self.official_base_used_components = tuple(getattr(family_model, "official_base_used_components", ()))
        self.official_base_unused_components = tuple(getattr(family_model, "official_base_unused_components", ()))
        super().__init__(
            tts_model=family_model.tts_model,
            tts_processor=family_model.tts_processor,
            sample_rate_hz=int(family_model.sample_rate_hz),
            speaker_embedding_backend=str(family_model.speaker_embedding_backend),
            stop_threshold=float(family_model.tts_stop_threshold),
            minlenratio=float(family_model.tts_minlenratio),
            maxlenratio=float(family_model.tts_maxlenratio),
            max_speech_positions=int(family_model.tts_max_speech_positions),
            row_name="full_shared_tts_family_baseline",
            metadata_shared_modules=(
                family_model.shared_wrapped_encoder,
                family_model.shared_wrapped_decoder,
            ),
            metadata_private_modules=(
                family_model.tts_model.speecht5.encoder.prenet,
                family_model.tts_model.speecht5.decoder.prenet,
                family_model.tts_model.speech_decoder_postnet,
            ),
        )
        family_metadata = getattr(family_model, "metadata", None)
        if family_metadata is not None and is_dataclass(family_metadata):
            self.metadata = replace(
                family_metadata,
                row_name="full_shared_tts_family_baseline",
                model_name="full_shared_tts_family_baseline",
                sharing_regime="full_shared_tts_family_baseline",
                total_parameter_count=self.metadata.total_parameter_count,
                shared_parameter_count=self.metadata.shared_parameter_count,
                private_parameter_count=self.metadata.private_parameter_count,
            )


class FactorizedTTSFamilyBaselineModel(_TTSFamilyBaselineBase):
    def __init__(self, **kwargs) -> None:
        family_model = _build_factorized_family_model(**kwargs)
        self.official_base_artifact_metadata = getattr(family_model, "official_base_artifact_metadata", None)
        self.official_base_used_components = tuple(getattr(family_model, "official_base_used_components", ()))
        self.official_base_unused_components = tuple(getattr(family_model, "official_base_unused_components", ()))
        super().__init__(
            tts_model=family_model.tts_model,
            tts_processor=family_model.tts_processor,
            sample_rate_hz=int(family_model.sample_rate_hz),
            speaker_embedding_backend=str(family_model.speaker_embedding_backend),
            stop_threshold=float(family_model.tts_stop_threshold),
            minlenratio=float(family_model.tts_minlenratio),
            maxlenratio=float(family_model.tts_maxlenratio),
            max_speech_positions=int(family_model.tts_max_speech_positions),
            row_name="factorized_tts_family_baseline",
            metadata_shared_modules=(
                family_model.shared_wrapped_encoder,
                family_model.shared_decoder_prefix,
            ),
            metadata_private_modules=(
                family_model.tts_private_decoder_suffix,
                family_model.tts_model.speecht5.encoder.prenet,
                family_model.tts_model.speecht5.decoder.prenet,
                family_model.tts_model.speech_decoder_postnet,
            ),
        )
        self.shared_decoder_prefix = family_model.shared_decoder_prefix
        self.tts_private_decoder_suffix = family_model.tts_private_decoder_suffix
        family_metadata = getattr(family_model, "metadata", None)
        if family_metadata is not None and is_dataclass(family_metadata):
            self.metadata = replace(
                family_metadata,
                row_name="factorized_tts_family_baseline",
                model_name="factorized_tts_family_baseline",
                sharing_regime="factorized_tts_family_baseline",
                total_parameter_count=self.metadata.total_parameter_count,
                shared_parameter_count=self.metadata.shared_parameter_count,
                private_parameter_count=self.metadata.private_parameter_count,
            )
