from __future__ import annotations

import copy

from torch import nn

from src.models.unified.canonical_utils import build_model_metadata
from src.models.unified.factorized_baseline_core import FactorizedSpeechT5Decoder, _iter_non_null_modules
from src.models.unified.full_shared_baseline_core import FullSharedBaselineCoreModel


class PrivateTTSTailControlCoreModel(FullSharedBaselineCoreModel):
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
        decoder_shared_prefix_layers: int,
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
        self.decoder_shared_prefix_layers = int(decoder_shared_prefix_layers)
        super().__init__(
            asr_pretrained_model_name_or_path=asr_pretrained_model_name_or_path,
            asr_processor_name_or_path=asr_processor_name_or_path,
            tts_pretrained_model_name_or_path=tts_pretrained_model_name_or_path,
            tts_processor_name_or_path=tts_processor_name_or_path,
            official_base_repo_id=official_base_repo_id,
            official_base_checkpoint_file=official_base_checkpoint_file,
            shared_backbone_init_strategy=shared_backbone_init_strategy,
            shared_backbone_init_source=shared_backbone_init_source,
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
        self._attach_private_tts_tail_decoder()
        self.metadata = build_model_metadata(
            row_name="private_tts_tail_control_core",
            model_name="private_tts_tail_control_core",
            sharing_regime="private_tts_tail_control_core",
            shared_modules=(self.shared_wrapped_encoder, self.shared_wrapped_decoder),
            private_modules=_iter_non_null_modules(
                getattr(self.asr_model.speecht5.encoder, "prenet", None),
                getattr(self.asr_model.speecht5.decoder, "prenet", None),
                getattr(self.asr_model, "text_decoder_postnet", None),
                getattr(self.tts_model.speecht5.encoder, "prenet", None),
                getattr(self.tts_model.speecht5.decoder, "prenet", None),
                getattr(self.tts_model, "speech_decoder_prenet", None),
                getattr(self.tts_model, "speech_decoder_postnet", None),
                self.tts_private_decoder_suffix,
                self.tts_speaker_embedding,
                self.tts_speaker_embedding_projection,
            ),
            has_acoustic_latent=False,
        )
        self._apply_private_tts_tail_freeze_policy()

    def _attach_private_tts_tail_decoder(self) -> None:
        if not hasattr(self.shared_wrapped_decoder, "layers"):
            raise ValueError("Private-TTS-tail control expected the shared decoder to expose transformer layers")
        decoder_layers = list(self.shared_wrapped_decoder.layers)
        total_layers = len(decoder_layers)
        shared_prefix_layers = int(self.decoder_shared_prefix_layers)
        if shared_prefix_layers <= 0 or shared_prefix_layers >= total_layers:
            raise ValueError(
                "Private-TTS-tail control requires decoder_shared_prefix_layers to leave both shared and private "
                f"TTS decoder capacity, received decoder_shared_prefix_layers={shared_prefix_layers} "
                f"for total_layers={total_layers}."
            )
        self.shared_decoder_prefix = tuple(decoder_layers[:shared_prefix_layers])
        self.tts_private_decoder_suffix = nn.ModuleList(copy.deepcopy(decoder_layers[shared_prefix_layers:]))
        self.tts_private_tail_decoder = FactorizedSpeechT5Decoder(
            config=self.tts_model.config,
            shared_layers=self.shared_decoder_prefix,
            private_layers=self.tts_private_decoder_suffix,
        )
        if not hasattr(self.tts_model.speecht5.decoder, "wrapped_decoder"):
            raise ValueError("Private-TTS-tail control TTS decoder is missing wrapped_decoder")
        self.tts_model.speecht5.decoder.wrapped_decoder = self.tts_private_tail_decoder

    def _apply_private_tts_tail_freeze_policy(self) -> None:
        if not self.freeze_backbone:
            return
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        named_modules = {
            "shared_wrapped_encoder": self.shared_wrapped_encoder,
            "shared_wrapped_decoder": self.shared_wrapped_decoder,
            "tts_private_decoder_suffix": self.tts_private_decoder_suffix,
        }
        for module_name, module in named_modules.items():
            if module_name in self.trainable_modules:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        for name, parameter in self.named_parameters():
            if any(name.startswith(prefix) for prefix in self.trainable_modules if prefix not in named_modules):
                parameter.requires_grad_(True)
        if not any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError(
                "Private-TTS-tail control freeze_backbone=true left no trainable parameters. "
                f"Configured trainable_modules={self.trainable_modules!r} did not match the live model."
            )
