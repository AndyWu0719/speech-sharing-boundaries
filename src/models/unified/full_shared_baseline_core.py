from __future__ import annotations

import copy
import math

import torch
from torch import nn

from src.data.batch_types import ASRBatch, TTSBatch
from src.models.baselines.asr_speecht5_warmstart_a1 import (
    _load_a1_speecht5_model as _load_full_shared_baseline_asr_speecht5_model,
)
from src.models.baselines.asr_speecht5_warmstart_a1 import (
    _load_a1_speecht5_processor as _load_full_shared_baseline_asr_speecht5_processor,
)
from src.models.baselines.tts_speecht5_common import prepare_speecht5_spectrogram_labels
from src.models.baselines.tts_speecht5_warmstart_a1 import (
    _load_a1_tts_speecht5_model as _load_full_shared_baseline_tts_speecht5_model,
)
from src.models.baselines.tts_speecht5_warmstart_a1 import (
    _load_a1_tts_speecht5_processor as _load_full_shared_baseline_tts_speecht5_processor,
)
from src.models.unified.canonical_utils import build_model_metadata
from src.models.unified.speecht5_official_base import load_converted_official_base_shared_backbone


def _resolve_hidden_size(module: nn.Module) -> int:
    config = getattr(module, "config", None)
    for attribute_name in ("hidden_size", "d_model"):
        value = getattr(config, attribute_name, None)
        if value is not None:
            return int(value)
    raise ValueError("Full-shared baseline could not infer the pretrained hidden size from the live model config")


def _resolve_wrapped_encoder(route_encoder: nn.Module) -> nn.Module:
    wrapped_encoder = getattr(route_encoder, "wrapped_encoder", None)
    if wrapped_encoder is None:
        raise ValueError(
            "Full-shared baseline expected each route encoder to expose a wrapped_encoder boundary "
            "for the shared SpeechT5 encoder stack."
        )
    return wrapped_encoder


def _resolve_wrapped_decoder(route_decoder: nn.Module) -> nn.Module:
    wrapped_decoder = getattr(route_decoder, "wrapped_decoder", None)
    if wrapped_decoder is None:
        raise ValueError(
            "Full-shared baseline expected each route decoder to expose a wrapped_decoder boundary "
            "for the shared SpeechT5 decoder stack."
        )
    return wrapped_decoder


def _iter_non_null_modules(*modules: nn.Module | None):
    return tuple(module for module in modules if module is not None)


class FullSharedBaselineCoreModel(nn.Module):
    uses_native_asr_loss = True
    uses_native_tts_loss = True
    uses_generate_asr = True
    uses_processor_texts = True
    uses_warmstart_pretrained_backbone = True

    def __init__(
        self,
        *,
        asr_pretrained_model_name_or_path: str,
        asr_processor_name_or_path: str,
        tts_pretrained_model_name_or_path: str,
        tts_processor_name_or_path: str,
        official_base_repo_id: str,
        official_base_checkpoint_file: str,
        shared_backbone_init_strategy: str,
        shared_backbone_init_source: str,
        sample_rate_hz: int,
        tts_num_speakers: int,
        tts_speaker_embedding_dim: int,
        freeze_backbone: bool,
        trainable_modules: tuple[str, ...],
        future_unfreeze_modules: tuple[str, ...],
        local_files_only: bool,
        cache_dir: str | None,
        asr_max_generation_length: int,
        tts_stop_threshold: float,
        tts_minlenratio: float,
        tts_maxlenratio: float,
        tts_max_speech_positions: int,
        official_base_converted_dir: str | None = None,
    ) -> None:
        super().__init__()
        if sample_rate_hz <= 0:
            raise ValueError("Full-shared baseline requires a positive sample rate")
        if tts_num_speakers <= 0:
            raise ValueError("Full-shared baseline requires tts_num_speakers > 0")
        self.sample_rate_hz = sample_rate_hz
        self.official_base_repo_id = official_base_repo_id
        self.official_base_checkpoint_file = official_base_checkpoint_file
        self.official_base_converted_dir = official_base_converted_dir
        self.shared_backbone_init_strategy = shared_backbone_init_strategy
        self.shared_backbone_init_source = shared_backbone_init_source
        self.official_base_artifact_metadata: dict[str, object] | None = None
        self.freeze_backbone = freeze_backbone
        self.trainable_modules = trainable_modules
        self.future_unfreeze_modules = future_unfreeze_modules
        self.local_files_only = local_files_only
        self.cache_dir = cache_dir
        self.asr_max_generation_length = asr_max_generation_length
        self.tts_stop_threshold = tts_stop_threshold
        self.tts_minlenratio = tts_minlenratio
        self.tts_maxlenratio = tts_maxlenratio
        self.tts_max_speech_positions = tts_max_speech_positions

        self.asr_processor = _load_full_shared_baseline_asr_speecht5_processor(
            asr_processor_name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        self.tts_processor = _load_full_shared_baseline_tts_speecht5_processor(
            tts_processor_name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        self.asr_model = _load_full_shared_baseline_asr_speecht5_model(
            asr_pretrained_model_name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        self.tts_model = _load_full_shared_baseline_tts_speecht5_model(
            tts_pretrained_model_name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )

        hidden_size = _resolve_hidden_size(self.asr_model)
        tts_hidden_size = _resolve_hidden_size(self.tts_model)
        if hidden_size != tts_hidden_size:
            raise ValueError(
                "Full-shared baseline requires matching hidden sizes across the ASR and TTS anchors, "
                f"received asr_hidden_size={hidden_size} and tts_hidden_size={tts_hidden_size}"
            )

        self.shared_wrapped_encoder, self.shared_wrapped_decoder = self._build_shared_backbone(
            shared_backbone_init_strategy=shared_backbone_init_strategy,
            shared_backbone_init_source=shared_backbone_init_source,
        )
        self._attach_shared_wrapped_encoder(self.asr_model.speecht5.encoder)
        self._attach_shared_wrapped_encoder(self.tts_model.speecht5.encoder)
        self._attach_shared_wrapped_decoder(self.asr_model.speecht5.decoder)
        self._attach_shared_wrapped_decoder(self.tts_model.speecht5.decoder)

        self.tts_speaker_embedding = nn.Embedding(tts_num_speakers, tts_speaker_embedding_dim)
        self.tts_speaker_embedding_projection = nn.Linear(
            tts_speaker_embedding_dim,
            int(self.tts_model.config.speaker_embedding_dim),
            bias=False,
        )
        self.metadata = build_model_metadata(
            row_name="full_shared_baseline_core",
            model_name="full_shared_baseline_core",
            sharing_regime="full_shared_baseline_core",
            shared_modules=(self.shared_wrapped_encoder, self.shared_wrapped_decoder),
            private_modules=_iter_non_null_modules(
                getattr(self.asr_model.speecht5.encoder, "prenet", None),
                getattr(self.asr_model.speecht5.decoder, "prenet", None),
                getattr(self.asr_model, "text_decoder_postnet", None),
                getattr(self.tts_model.speecht5.encoder, "prenet", None),
                getattr(self.tts_model.speecht5.decoder, "prenet", None),
                getattr(self.tts_model, "speech_decoder_prenet", None),
                getattr(self.tts_model, "speech_decoder_postnet", None),
                self.tts_speaker_embedding,
                self.tts_speaker_embedding_projection,
            ),
            has_acoustic_latent=False,
        )
        self._apply_freeze_policy()

    def _build_shared_backbone(
        self,
        *,
        shared_backbone_init_strategy: str,
        shared_backbone_init_source: str,
    ) -> tuple[nn.Module, nn.Module]:
        strategy_name = str(shared_backbone_init_strategy).lower()
        if strategy_name == "official_base_converted":
            if self.official_base_converted_dir in (None, "", "null"):
                self.official_base_converted_dir = None
            shared_encoder = copy.deepcopy(_resolve_wrapped_encoder(self.asr_model.speecht5.encoder))
            shared_decoder = copy.deepcopy(_resolve_wrapped_decoder(self.asr_model.speecht5.decoder))
            converted_encoder_state, converted_decoder_state, metadata = load_converted_official_base_shared_backbone(
                self.official_base_converted_dir,
                repo_id=self.official_base_repo_id,
                checkpoint_file=self.official_base_checkpoint_file,
            )
            if metadata.get("source_repo_id") not in {None, self.official_base_repo_id}:
                raise ValueError(
                    "Full-shared baseline official-base artifact repo mismatch: "
                    f"expected {self.official_base_repo_id!r}, received {metadata.get('source_repo_id')!r}."
                )
            if metadata.get("source_checkpoint_file") not in {None, self.official_base_checkpoint_file}:
                raise ValueError(
                    "Full-shared baseline official-base artifact checkpoint mismatch: "
                    f"expected {self.official_base_checkpoint_file!r}, "
                    f"received {metadata.get('source_checkpoint_file')!r}."
                )
            shared_encoder.load_state_dict(converted_encoder_state, strict=True)
            shared_decoder.load_state_dict(converted_decoder_state, strict=True)
            self.official_base_artifact_metadata = metadata
            return shared_encoder, shared_decoder
        if strategy_name != "task_checkpoint_fallback":
            raise ValueError(
                "Full-shared baseline supports shared_backbone_init_strategy values "
                "{'task_checkpoint_fallback', 'official_base_converted'}."
            )

        source_name = str(shared_backbone_init_source).lower()
        if source_name == "asr":
            source_encoder = _resolve_wrapped_encoder(self.asr_model.speecht5.encoder)
            source_decoder = _resolve_wrapped_decoder(self.asr_model.speecht5.decoder)
        elif source_name == "tts":
            source_encoder = _resolve_wrapped_encoder(self.tts_model.speecht5.encoder)
            source_decoder = _resolve_wrapped_decoder(self.tts_model.speecht5.decoder)
        else:
            raise ValueError(
                "Full-shared baseline requires shared_backbone_init_source to be one of {'asr', 'tts'}."
            )
        return copy.deepcopy(source_encoder), copy.deepcopy(source_decoder)

    def _attach_shared_wrapped_encoder(self, route_encoder: nn.Module) -> None:
        if hasattr(route_encoder, "wrapped_encoder"):
            route_encoder.wrapped_encoder = self.shared_wrapped_encoder
            return
        raise ValueError(
            "Full-shared baseline expected each route encoder to expose a wrapped_encoder boundary "
            "for the shared SpeechT5 encoder stack."
        )

    def _attach_shared_wrapped_decoder(self, route_decoder: nn.Module) -> None:
        if hasattr(route_decoder, "wrapped_decoder"):
            route_decoder.wrapped_decoder = self.shared_wrapped_decoder
            return
        raise ValueError(
            "Full-shared baseline expected each route decoder to expose a wrapped_decoder boundary "
            "for the shared SpeechT5 decoder stack."
        )

    def _apply_freeze_policy(self) -> None:
        if not self.freeze_backbone:
            return
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        if "shared_wrapped_encoder" in self.trainable_modules:
            for parameter in self.shared_wrapped_encoder.parameters():
                parameter.requires_grad_(True)
        if "shared_wrapped_decoder" in self.trainable_modules:
            for parameter in self.shared_wrapped_decoder.parameters():
                parameter.requires_grad_(True)
        for name, parameter in self.named_parameters():
            if any(
                name.startswith(prefix)
                for prefix in self.trainable_modules
                if prefix not in {"shared_wrapped_encoder", "shared_wrapped_decoder"}
            ):
                parameter.requires_grad_(True)
        if not any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError(
                "Full-shared baseline freeze_backbone=true left no trainable parameters. "
                f"Configured trainable_modules={self.trainable_modules!r} did not match the live model."
            )

    def _encode_asr_audio(self, audio: torch.Tensor, audio_lens: torch.Tensor) -> dict[str, torch.Tensor]:
        audio_list = [
            audio[index, : int(audio_lens[index].item())].detach().cpu().float().numpy()
            for index in range(audio.shape[0])
        ]
        encoded = self.asr_processor(
            audio=audio_list,
            sampling_rate=self.sample_rate_hz,
            return_tensors="pt",
            padding=True,
        )
        return {key: value.to(audio.device) for key, value in encoded.items()}

    def _encode_asr_text_targets(self, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        if not texts:
            raise ValueError("Full-shared baseline ASR route requires non-empty raw texts")
        encoded = self.asr_processor(text_target=texts, return_tensors="pt", padding=True)
        labels = encoded["input_ids"].clone()
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            labels = labels.masked_fill(attention_mask.eq(0), -100)
        result = {"labels": labels.to(device)}
        if attention_mask is not None:
            result["decoder_attention_mask"] = attention_mask.to(device)
        return result

    def _encode_tts_texts(self, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        if not texts:
            raise ValueError("Full-shared baseline TTS route requires non-empty raw texts")
        encoded = self.tts_processor(text=texts, return_tensors="pt", padding=True)
        return {
            "input_ids": encoded["input_ids"].to(device),
            "attention_mask": encoded["attention_mask"].to(device),
        }

    def _tts_speaker_embeddings(self, speaker_id: torch.Tensor) -> torch.Tensor:
        return self.tts_speaker_embedding_projection(self.tts_speaker_embedding(speaker_id))

    def _resolve_tts_speaker_embeddings(self, batch: TTSBatch) -> torch.Tensor:
        return self._tts_speaker_embeddings(batch.speaker_id)

    def _resolve_tts_generate_length_controls(
        self,
        *,
        text_sequence_length: int,
        max_frames: int | None,
    ) -> tuple[int, float, float]:
        frame_cap = (
            self.tts_max_speech_positions
            if max_frames is None
            else min(int(max_frames), self.tts_max_speech_positions)
        )
        if frame_cap <= 0:
            raise ValueError("Unified SpeechT5 U_full TTS route requires a positive frame cap")
        reduction_factor = int(self.tts_model.config.reduction_factor)
        decoder_step_cap = max(1, math.ceil(frame_cap / reduction_factor))
        effective_maxlenratio = min(
            float(self.tts_maxlenratio),
            (decoder_step_cap * reduction_factor) / max(int(text_sequence_length), 1),
        )
        effective_minlenratio = min(float(self.tts_minlenratio), effective_maxlenratio)
        return frame_cap, effective_minlenratio, effective_maxlenratio

    def forward_asr(self, batch: ASRBatch) -> dict[str, torch.Tensor]:
        if batch.texts is None:
            raise ValueError("Unified SpeechT5 U_full ASR route requires raw texts from ASRCollator")
        encoded_audio = self._encode_asr_audio(batch.audio, batch.audio_lens)
        encoded_targets = self._encode_asr_text_targets(batch.texts, batch.audio.device)
        outputs = self.asr_model(
            input_values=encoded_audio["input_values"],
            attention_mask=encoded_audio.get("attention_mask"),
            labels=encoded_targets["labels"],
            decoder_attention_mask=encoded_targets.get("decoder_attention_mask"),
            return_dict=True,
        )
        return {
            "loss": outputs.loss if outputs.loss is not None else torch.zeros((), device=batch.audio.device),
            "logits": outputs.logits,
        }

    def generate_asr(
        self,
        batch: ASRBatch,
        *,
        num_beams: int,
        max_length: int | None = None,
    ) -> dict[str, list[str] | torch.Tensor]:
        encoded_audio = self._encode_asr_audio(batch.audio, batch.audio_lens)
        predicted_ids = self.asr_model.generate(
            input_values=encoded_audio["input_values"],
            attention_mask=encoded_audio.get("attention_mask"),
            num_beams=max(int(num_beams), 1),
            max_length=self.asr_max_generation_length if max_length is None else int(max_length),
        )
        return {
            "predicted_ids": predicted_ids,
            "hypotheses": self.asr_processor.batch_decode(predicted_ids, skip_special_tokens=True),
        }

    def forward_tts(self, batch: TTSBatch) -> dict[str, torch.Tensor]:
        if batch.texts is None:
            raise ValueError("Unified SpeechT5 U_full TTS route requires raw texts from TTSCollator")
        encoded = self._encode_tts_texts(batch.texts, batch.mel.device)
        outputs = self.tts_model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            speaker_embeddings=self._resolve_tts_speaker_embeddings(batch),
            labels=prepare_speecht5_spectrogram_labels(
                batch.mel,
                batch.mel_lens,
                reduction_factor=int(self.tts_model.config.reduction_factor),
            ),
            return_dict=True,
        )
        return {
            "mel": outputs.spectrogram[:, : batch.mel.shape[1], :],
            "loss": outputs.loss if outputs.loss is not None else torch.zeros((), device=batch.mel.device),
        }

    def generate_tts(
        self,
        batch: TTSBatch,
        *,
        max_frames: int | None = None,
    ) -> dict[str, torch.Tensor]:
        if batch.texts is None:
            raise ValueError("Unified SpeechT5 U_full TTS route requires raw texts from TTSCollator")
        encoded = self._encode_tts_texts(batch.texts, batch.mel.device)
        frame_cap, effective_minlenratio, effective_maxlenratio = self._resolve_tts_generate_length_controls(
            text_sequence_length=encoded["input_ids"].shape[1],
            max_frames=max_frames,
        )
        spectrograms, lengths = self.tts_model.generate(
            encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            speaker_embeddings=self._resolve_tts_speaker_embeddings(batch),
            threshold=self.tts_stop_threshold,
            minlenratio=effective_minlenratio,
            maxlenratio=effective_maxlenratio,
            return_output_lengths=True,
        )
        predicted_mel_lens = torch.tensor(lengths, dtype=torch.long, device=batch.mel.device)
        spectrograms = spectrograms[:, :frame_cap, :]
        predicted_mel_lens = predicted_mel_lens.clamp_max(frame_cap)
        return {
            "mel": spectrograms,
            "predicted_mel_lens": predicted_mel_lens,
        }
