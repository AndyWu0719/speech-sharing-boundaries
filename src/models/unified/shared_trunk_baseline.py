from __future__ import annotations

import torch

from src.data.batch_types import TTSBatch
from src.models.baselines.speaker_embeddings import resolve_speaker_embeddings
from src.models.unified.canonical_utils import build_model_metadata
from src.models.unified.full_shared_baseline import _resolve_asr_text_decoder_postnet
from src.models.unified.shared_trunk_baseline_core import SharedTrunkBaselineCoreModel
from src.models.unified.speecht5_official_base import load_converted_official_base_module_bundle


class SharedTrunkBaselineModel(SharedTrunkBaselineCoreModel):
    uses_faithful_official_base_init = True
    uses_continuous_speaker_conditioning = True

    def __init__(
        self,
        *,
        asr_pretrained_model_name_or_path: str,
        asr_processor_name_or_path: str,
        tts_pretrained_model_name_or_path: str,
        tts_processor_name_or_path: str,
        official_base_repo_id: str,
        official_base_checkpoint_file: str,
        official_base_converted_dir: str | None,
        sample_rate_hz: int,
        tts_num_speakers: int,
        tts_speaker_embedding_dim: int,
        speaker_embedding_backend: str,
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
        encoder_private_prefix_layers: int,
        decoder_shared_prefix_layers: int,
    ) -> None:
        super().__init__(
            asr_pretrained_model_name_or_path=asr_pretrained_model_name_or_path,
            asr_processor_name_or_path=asr_processor_name_or_path,
            tts_pretrained_model_name_or_path=tts_pretrained_model_name_or_path,
            tts_processor_name_or_path=tts_processor_name_or_path,
            official_base_repo_id=official_base_repo_id,
            official_base_checkpoint_file=official_base_checkpoint_file,
            shared_backbone_init_strategy="official_base_converted",
            shared_backbone_init_source="asr",
            encoder_private_prefix_layers=encoder_private_prefix_layers,
            decoder_shared_prefix_layers=decoder_shared_prefix_layers,
            sample_rate_hz=sample_rate_hz,
            tts_num_speakers=tts_num_speakers,
            tts_speaker_embedding_dim=tts_speaker_embedding_dim,
            freeze_backbone=freeze_backbone,
            trainable_modules=trainable_modules,
            future_unfreeze_modules=future_unfreeze_modules,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
            asr_max_generation_length=asr_max_generation_length,
            tts_stop_threshold=tts_stop_threshold,
            tts_minlenratio=tts_minlenratio,
            tts_maxlenratio=tts_maxlenratio,
            tts_max_speech_positions=tts_max_speech_positions,
            official_base_converted_dir=official_base_converted_dir,
        )
        self.speaker_embedding_backend = speaker_embedding_backend
        del self.tts_speaker_embedding
        del self.tts_speaker_embedding_projection
        component_states, metadata = load_converted_official_base_module_bundle(
            self.official_base_converted_dir,
            repo_id=self.official_base_repo_id,
            checkpoint_file=self.official_base_checkpoint_file,
        )
        if metadata.get("source_repo_id") not in {None, self.official_base_repo_id}:
            raise ValueError(
                "Shared-trunk baseline official-base artifact repo mismatch: "
                f"expected {self.official_base_repo_id!r}, received {metadata.get('source_repo_id')!r}."
            )
        if metadata.get("source_checkpoint_file") not in {None, self.official_base_checkpoint_file}:
            raise ValueError(
                "Shared-trunk baseline official-base artifact checkpoint mismatch: "
                f"expected {self.official_base_checkpoint_file!r}, "
                f"received {metadata.get('source_checkpoint_file')!r}."
            )
        self._load_faithful_official_route_modules(component_states)
        self.official_base_artifact_metadata = metadata
        self.official_base_used_components = (
            "shared_wrapped_encoder",
            "shared_wrapped_decoder",
            "speech_encoder_prenet",
            "text_encoder_prenet",
            "text_decoder_prenet",
            "text_decoder_postnet",
            "speech_decoder_prenet",
            "speech_decoder_postnet",
        )
        available_components = tuple(str(name) for name in metadata.get("available_components", ()))
        self.official_base_unused_components = tuple(
            component_name for component_name in available_components if component_name not in self.official_base_used_components
        )
        self.metadata = build_model_metadata(
            row_name="shared_trunk_baseline",
            model_name="shared_trunk_baseline",
            sharing_regime="shared_trunk_baseline",
            shared_modules=(
                self.shared_encoder_layer_norm,
                self.shared_encoder_embed_positions,
                self.shared_encoder_suffix,
                self.shared_decoder_prefix,
            ),
            private_modules=(
                self.asr_private_encoder_prefix,
                self.tts_private_encoder_prefix,
                self.asr_private_decoder_suffix,
                self.tts_private_decoder_suffix,
                self.asr_model.speecht5.encoder.prenet,
                self.asr_model.speecht5.decoder.prenet,
                _resolve_asr_text_decoder_postnet(self.asr_model),
                self.tts_model.speecht5.encoder.prenet,
                self.tts_model.speecht5.decoder.prenet,
                self.tts_model.speech_decoder_postnet,
            ),
            has_acoustic_latent=False,
        )

    def _load_faithful_official_route_modules(self, component_states: dict[str, dict[str, object]]) -> None:
        self.asr_model.speecht5.encoder.prenet.load_state_dict(component_states["speech_encoder_prenet"], strict=True)
        self.asr_model.speecht5.decoder.prenet.load_state_dict(component_states["text_decoder_prenet"], strict=True)
        _resolve_asr_text_decoder_postnet(self.asr_model).load_state_dict(
            component_states["text_decoder_postnet"],
            strict=True,
        )
        self.tts_model.speecht5.encoder.prenet.load_state_dict(component_states["text_encoder_prenet"], strict=True)
        self.tts_model.speecht5.decoder.prenet.load_state_dict(component_states["speech_decoder_prenet"], strict=True)
        self.tts_model.speech_decoder_postnet.load_state_dict(component_states["speech_decoder_postnet"], strict=True)

    def _resolve_tts_speaker_embeddings(self, batch: TTSBatch) -> torch.Tensor:
        if batch.speaker_embedding is None and batch.ref_audio is None:
            raise ValueError(
                "Shared-trunk baseline TTS route requires ref_audio or cached speaker_embedding "
                "for SpeechT5-style continuous speaker conditioning"
            )
        return resolve_speaker_embeddings(
            speaker_embedding=batch.speaker_embedding,
            ref_audio=batch.ref_audio,
            ref_audio_lens=batch.ref_audio_lens,
            sample_rate_hz=self.sample_rate_hz,
            backend_name=self.speaker_embedding_backend,
            target_dim=int(self.tts_model.config.speaker_embedding_dim),
            device=batch.mel.device,
        )
