from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import nn
import torch.nn.functional as F

from src.models.baselines.tts_speecht5_common import prepare_speecht5_spectrogram_labels


@lru_cache(maxsize=4)
def _load_a1_tts_speecht5_processor(
    name_or_path: str,
    *,
    local_files_only: bool,
    cache_dir: str | None,
):
    try:
        from transformers import SpeechT5Processor
    except ImportError as error:  # pragma: no cover - depends on transformers install
        raise RuntimeError("A1 warm-start SpeechT5 requires transformers in conda env 'unified-asr-tts'.") from error

    try:
        return SpeechT5Processor.from_pretrained(
            name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    except OSError as error:  # pragma: no cover - depends on local HF cache
        raise RuntimeError(
            "A1 warm-start SpeechT5 processor could not be loaded from the local Hugging Face cache. "
            "Populate the cache in conda env 'unified-asr-tts' or override model.local_files_only=false intentionally."
        ) from error


def _load_a1_tts_speecht5_model(
    name_or_path: str,
    *,
    local_files_only: bool,
    cache_dir: str | None,
) -> nn.Module:
    try:
        from transformers import SpeechT5ForTextToSpeech
    except ImportError as error:  # pragma: no cover - depends on transformers install
        raise RuntimeError("A1 warm-start SpeechT5 requires transformers in conda env 'unified-asr-tts'.") from error

    try:
        return SpeechT5ForTextToSpeech.from_pretrained(
            name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    except OSError as error:  # pragma: no cover - depends on local HF cache
        raise RuntimeError(
            "A1 warm-start SpeechT5 weights could not be loaded from the local Hugging Face cache. "
            "Populate the cache in conda env 'unified-asr-tts' or override model.local_files_only=false intentionally."
        ) from error


class TTSSpeechT5WarmstartA1Model(nn.Module):
    uses_native_train_loss = True
    uses_processor_texts = True
    uses_warmstart_pretrained_backbone = True

    def __init__(
        self,
        *,
        pretrained_model_name_or_path: str,
        processor_name_or_path: str,
        speaker_embedding_dim: int,
        num_speakers: int,
        freeze_backbone: bool,
        trainable_modules: tuple[str, ...],
        future_unfreeze_modules: tuple[str, ...],
        local_files_only: bool,
        cache_dir: str | None,
        stop_threshold: float,
        minlenratio: float,
        maxlenratio: float,
        max_speech_positions: int,
    ) -> None:
        super().__init__()
        if num_speakers <= 0:
            raise ValueError("A1 warm-start SpeechT5 requires num_speakers > 0")
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.processor_name_or_path = processor_name_or_path
        self.local_files_only = local_files_only
        self.cache_dir = cache_dir
        self.stop_threshold = stop_threshold
        self.minlenratio = minlenratio
        self.maxlenratio = maxlenratio
        self.max_speech_positions = max_speech_positions
        self.freeze_backbone = freeze_backbone
        self.trainable_modules = trainable_modules
        self.future_unfreeze_modules = future_unfreeze_modules

        self.processor = _load_a1_tts_speecht5_processor(
            processor_name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        self.model = _load_a1_tts_speecht5_model(
            pretrained_model_name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        self.speaker_embedding = nn.Embedding(num_speakers, speaker_embedding_dim)
        self.speaker_embedding_projection = nn.Linear(
            speaker_embedding_dim,
            int(self.model.config.speaker_embedding_dim),
            bias=False,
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

    def _encode_texts(self, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        if not texts:
            raise ValueError("A1 warm-start SpeechT5 requires non-empty raw texts")
        encoded = self.processor(text=texts, return_tensors="pt", padding=True)
        return {
            "input_ids": encoded["input_ids"].to(device),
            "attention_mask": encoded["attention_mask"].to(device),
        }

    def _speaker_embeddings(
        self,
        *,
        speaker_id: torch.Tensor,
        speaker_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if speaker_embedding is not None:
            return self.speaker_embedding_projection(F.normalize(speaker_embedding, dim=-1))
        return self.speaker_embedding_projection(self.speaker_embedding(speaker_id))

    def _resolve_generate_length_controls(self, *, text_sequence_length: int, max_frames: int | None) -> tuple[int, float, float]:
        frame_cap = self.max_speech_positions if max_frames is None else min(int(max_frames), self.max_speech_positions)
        if frame_cap <= 0:
            raise ValueError("A1 warm-start SpeechT5 generate requires a positive frame cap")
        reduction_factor = int(self.model.config.reduction_factor)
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
        speaker_embedding: torch.Tensor | None = None,
        texts: list[str] | None = None,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        mel: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del text_tokens, text_lens, ref_audio, ref_audio_lens, ref_mel, ref_mel_lens
        if mel is None or mel_lens is None:
            raise ValueError("A1 warm-start SpeechT5 forward requires mel and mel_lens")
        if texts is None:
            raise ValueError("A1 warm-start SpeechT5 forward requires raw texts from TTSCollator")
        device = mel.device
        encoded = self._encode_texts(texts, device)
        outputs = self.model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            speaker_embeddings=self._speaker_embeddings(
                speaker_id=speaker_id,
                speaker_embedding=speaker_embedding,
            ),
            labels=prepare_speecht5_spectrogram_labels(
                mel,
                mel_lens,
                reduction_factor=int(self.model.config.reduction_factor),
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
        speaker_embedding: torch.Tensor | None = None,
        texts: list[str] | None = None,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        max_frames: int | None = None,
    ) -> dict[str, torch.Tensor]:
        del text_tokens, text_lens, ref_audio, ref_audio_lens, ref_mel, ref_mel_lens
        if texts is None:
            raise ValueError("A1 warm-start SpeechT5 generate requires raw texts from TTSCollator")
        encoded = self._encode_texts(texts, speaker_id.device)
        frame_cap, effective_minlenratio, effective_maxlenratio = self._resolve_generate_length_controls(
            text_sequence_length=encoded["input_ids"].shape[1],
            max_frames=max_frames,
        )
        spectrograms, lengths = self.model.generate(
            encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            speaker_embeddings=self._speaker_embeddings(
                speaker_id=speaker_id,
                speaker_embedding=speaker_embedding,
            ),
            threshold=self.stop_threshold,
            minlenratio=effective_minlenratio,
            maxlenratio=effective_maxlenratio,
            return_output_lengths=True,
        )
        predicted_mel_lens = torch.tensor(lengths, dtype=torch.long, device=speaker_id.device)
        spectrograms = spectrograms[:, :frame_cap, :]
        predicted_mel_lens = predicted_mel_lens.clamp_max(frame_cap)
        return {
            "mel": spectrograms,
            "predicted_mel_lens": predicted_mel_lens,
        }
