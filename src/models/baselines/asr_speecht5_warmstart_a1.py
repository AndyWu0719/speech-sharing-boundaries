from __future__ import annotations

from functools import lru_cache

import torch
from torch import nn


@lru_cache(maxsize=4)
def _load_a1_speecht5_processor(
    name_or_path: str,
    *,
    local_files_only: bool,
    cache_dir: str | None,
):
    try:
        from transformers import SpeechT5Processor
    except ImportError as error:  # pragma: no cover - depends on transformers install
        raise RuntimeError(
            "A1 SpeechT5 ASR warm-start requires transformers in conda env 'unified-asr-tts'."
        ) from error

    try:
        return SpeechT5Processor.from_pretrained(
            name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    except OSError as error:  # pragma: no cover - depends on local HF cache
        raise RuntimeError(
            "A1 SpeechT5 ASR processor could not be loaded from the local Hugging Face cache. "
            "Populate the cache in conda env 'unified-asr-tts' or override model.local_files_only=false intentionally."
        ) from error


def _load_a1_speecht5_model(
    name_or_path: str,
    *,
    local_files_only: bool,
    cache_dir: str | None,
) -> nn.Module:
    try:
        from transformers import SpeechT5ForSpeechToText
    except ImportError as error:  # pragma: no cover - depends on transformers install
        raise RuntimeError(
            "A1 SpeechT5 ASR warm-start requires transformers in conda env 'unified-asr-tts'."
        ) from error

    try:
        return SpeechT5ForSpeechToText.from_pretrained(
            name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    except OSError as error:  # pragma: no cover - depends on local HF cache
        raise RuntimeError(
            "A1 SpeechT5 ASR weights could not be loaded from the local Hugging Face cache. "
            "Populate the cache in conda env 'unified-asr-tts' or override model.local_files_only=false intentionally."
        ) from error


class ASRSpeechT5WarmstartA1Model(nn.Module):
    uses_native_train_loss = True
    uses_processor_texts = True
    uses_generate_transcription = True
    uses_warmstart_pretrained_backbone = True

    def __init__(
        self,
        *,
        pretrained_model_name_or_path: str,
        processor_name_or_path: str,
        sample_rate_hz: int,
        freeze_backbone: bool,
        trainable_modules: tuple[str, ...],
        future_unfreeze_modules: tuple[str, ...],
        local_files_only: bool,
        cache_dir: str | None,
        max_generation_length: int,
    ) -> None:
        super().__init__()
        if sample_rate_hz <= 0:
            raise ValueError("A1 SpeechT5 ASR warm-start requires a positive sample rate")
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.processor_name_or_path = processor_name_or_path
        self.sample_rate_hz = sample_rate_hz
        self.freeze_backbone = freeze_backbone
        self.trainable_modules = trainable_modules
        self.future_unfreeze_modules = future_unfreeze_modules
        self.local_files_only = local_files_only
        self.cache_dir = cache_dir
        self.max_generation_length = max_generation_length

        self.processor = _load_a1_speecht5_processor(
            processor_name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        self.model = _load_a1_speecht5_model(
            pretrained_model_name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        self._apply_freeze_policy()

    def _apply_freeze_policy(self) -> None:
        if not self.freeze_backbone:
            return
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for name, parameter in self.named_parameters():
            if any(name.startswith(prefix) for prefix in self.trainable_modules):
                parameter.requires_grad_(True)
        if not any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError(
                "A1 SpeechT5 ASR freeze_backbone=true left no trainable parameters. "
                f"Configured trainable_modules={self.trainable_modules!r} did not match the live model."
            )

    def _encode_audio(self, audio: torch.Tensor, audio_lens: torch.Tensor) -> dict[str, torch.Tensor]:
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

    def _encode_text_targets(self, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        if not texts:
            raise ValueError("A1 SpeechT5 ASR warm-start requires non-empty raw texts")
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
            raise ValueError("A1 SpeechT5 ASR warm-start forward requires raw texts from ASRCollator")
        encoded_audio = self._encode_audio(audio, audio_lens)
        encoded_targets = self._encode_text_targets(texts, audio.device)
        outputs = self.model(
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
        encoded_audio = self._encode_audio(audio, audio_lens)
        predicted_ids = self.model.generate(
            input_values=encoded_audio["input_values"],
            attention_mask=encoded_audio.get("attention_mask"),
            num_beams=max(int(num_beams), 1),
            max_length=self.max_generation_length if max_length is None else int(max_length),
        )
        return {
            "predicted_ids": predicted_ids,
            "hypotheses": self.processor.batch_decode(predicted_ids, skip_special_tokens=True),
        }
