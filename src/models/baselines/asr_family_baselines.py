from __future__ import annotations

from dataclasses import is_dataclass, replace

import torch
from torch import nn

from src.models.unified.canonical_utils import build_model_metadata
from src.models.unified.factorized_baseline import FactorizedBaselineModel
from src.models.unified.full_shared_baseline import FullSharedBaselineModel


def _build_full_shared_family_model(**kwargs) -> FullSharedBaselineModel:
    return FullSharedBaselineModel(**kwargs)


def _build_factorized_family_model(**kwargs) -> FactorizedBaselineModel:
    return FactorizedBaselineModel(**kwargs)


class _ASRFamilyBaselineBase(nn.Module):
    uses_native_train_loss = True
    uses_processor_texts = True
    uses_generate_transcription = True
    uses_warmstart_pretrained_backbone = True

    def __init__(
        self,
        *,
        asr_model: nn.Module,
        asr_processor,
        sample_rate_hz: int,
        max_generation_length: int,
        row_name: str,
        metadata_shared_modules: tuple[nn.Module, ...],
        metadata_private_modules: tuple[nn.Module, ...],
    ) -> None:
        super().__init__()
        self.sample_rate_hz = int(sample_rate_hz)
        self.max_generation_length = int(max_generation_length)
        self.asr_model = asr_model
        self.processor = asr_processor
        self.metadata = build_model_metadata(
            row_name=row_name,
            model_name=row_name,
            sharing_regime=row_name,
            shared_modules=metadata_shared_modules,
            private_modules=metadata_private_modules,
            has_acoustic_latent=False,
        )

    def _encode_asr_audio(self, audio: torch.Tensor, audio_lens: torch.Tensor) -> dict[str, torch.Tensor]:
        audio_list = [
            audio[index, : int(audio_lens[index].item())].detach().cpu().float().numpy()
            for index in range(audio.shape[0])
        ]
        encoded = self.processor(
            audio=audio_list,
            sampling_rate=self.sample_rate_hz,
            return_tensors="pt",
            padding=True,
        )
        return {key: value.to(audio.device) for key, value in encoded.items()}

    def _encode_asr_text_targets(self, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        if not texts:
            raise ValueError("ASR family baseline requires non-empty raw texts")
        encoded = self.processor(text_target=texts, return_tensors="pt", padding=True)
        labels = encoded["input_ids"].clone()
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            labels = labels.masked_fill(attention_mask.eq(0), -100)
        result = {"labels": labels.to(device)}
        if attention_mask is not None:
            result["decoder_attention_mask"] = attention_mask.to(device)
        return result

    def forward(
        self,
        *,
        audio: torch.Tensor,
        audio_lens: torch.Tensor,
        texts: list[str] | None,
    ) -> dict[str, torch.Tensor]:
        if texts is None:
            raise ValueError(f"{type(self).__name__} requires raw texts from ASRCollator")
        encoded_audio = self._encode_asr_audio(audio, audio_lens)
        encoded_targets = self._encode_asr_text_targets(texts, audio.device)
        outputs = self.asr_model(
            input_values=encoded_audio["input_values"],
            attention_mask=encoded_audio.get("attention_mask"),
            labels=encoded_targets["labels"],
            decoder_attention_mask=encoded_targets.get("decoder_attention_mask"),
            return_dict=True,
        )
        return {
            "loss": outputs.loss if outputs.loss is not None else torch.zeros((), device=audio.device),
            "logits": outputs.logits,
        }

    def generate(
        self,
        *,
        audio: torch.Tensor,
        audio_lens: torch.Tensor,
        num_beams: int,
        max_length: int | None = None,
    ) -> dict[str, list[str] | torch.Tensor]:
        encoded_audio = self._encode_asr_audio(audio, audio_lens)
        predicted_ids = self.asr_model.generate(
            input_values=encoded_audio["input_values"],
            attention_mask=encoded_audio.get("attention_mask"),
            num_beams=max(int(num_beams), 1),
            max_length=self.max_generation_length if max_length is None else int(max_length),
        )
        return {
            "predicted_ids": predicted_ids,
            "hypotheses": self.processor.batch_decode(predicted_ids, skip_special_tokens=True),
        }


class FullSharedASRFamilyBaselineModel(_ASRFamilyBaselineBase):
    def __init__(self, **kwargs) -> None:
        family_model = _build_full_shared_family_model(**kwargs)
        self.official_base_artifact_metadata = getattr(family_model, "official_base_artifact_metadata", None)
        self.official_base_used_components = tuple(getattr(family_model, "official_base_used_components", ()))
        self.official_base_unused_components = tuple(getattr(family_model, "official_base_unused_components", ()))
        super().__init__(
            asr_model=family_model.asr_model,
            asr_processor=family_model.asr_processor,
            sample_rate_hz=int(family_model.sample_rate_hz),
            max_generation_length=int(family_model.asr_max_generation_length),
            row_name="full_shared_asr_family_baseline",
            metadata_shared_modules=(
                family_model.shared_wrapped_encoder,
                family_model.shared_wrapped_decoder,
            ),
            metadata_private_modules=(
                family_model.asr_model.speecht5.encoder.prenet,
                family_model.asr_model.speecht5.decoder.prenet,
                family_model.asr_model.text_decoder_postnet,
            ),
        )
        family_metadata = getattr(family_model, "metadata", None)
        if family_metadata is not None and is_dataclass(family_metadata):
            self.metadata = replace(
                family_metadata,
                row_name="full_shared_asr_family_baseline",
                model_name="full_shared_asr_family_baseline",
                sharing_regime="full_shared_asr_family_baseline",
                total_parameter_count=self.metadata.total_parameter_count,
                shared_parameter_count=self.metadata.shared_parameter_count,
                private_parameter_count=self.metadata.private_parameter_count,
            )


class FactorizedASRFamilyBaselineModel(_ASRFamilyBaselineBase):
    def __init__(self, **kwargs) -> None:
        family_model = _build_factorized_family_model(**kwargs)
        self.official_base_artifact_metadata = getattr(family_model, "official_base_artifact_metadata", None)
        self.official_base_used_components = tuple(getattr(family_model, "official_base_used_components", ()))
        self.official_base_unused_components = tuple(getattr(family_model, "official_base_unused_components", ()))
        super().__init__(
            asr_model=family_model.asr_model,
            asr_processor=family_model.asr_processor,
            sample_rate_hz=int(family_model.sample_rate_hz),
            max_generation_length=int(family_model.asr_max_generation_length),
            row_name="factorized_asr_family_baseline",
            metadata_shared_modules=(
                family_model.shared_wrapped_encoder,
                family_model.shared_decoder_prefix,
            ),
            metadata_private_modules=(
                family_model.asr_private_decoder_suffix,
                family_model.asr_model.speecht5.encoder.prenet,
                family_model.asr_model.speecht5.decoder.prenet,
                family_model.asr_model.text_decoder_postnet,
            ),
        )
        self.shared_decoder_prefix = family_model.shared_decoder_prefix
        self.asr_private_decoder_suffix = family_model.asr_private_decoder_suffix
        family_metadata = getattr(family_model, "metadata", None)
        if family_metadata is not None and is_dataclass(family_metadata):
            self.metadata = replace(
                family_metadata,
                row_name="factorized_asr_family_baseline",
                model_name="factorized_asr_family_baseline",
                sharing_regime="factorized_asr_family_baseline",
                total_parameter_count=self.metadata.total_parameter_count,
                shared_parameter_count=self.metadata.shared_parameter_count,
                private_parameter_count=self.metadata.private_parameter_count,
            )
