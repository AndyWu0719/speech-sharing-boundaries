from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.speecht5.modeling_speecht5 import (
    _prepare_4d_attention_mask,
    is_deepspeed_zero3_enabled,
    is_fsdp_managed_module,
)

from src.models.unified.canonical_utils import build_model_metadata
from src.models.unified.factorized_baseline_core import (
    FactorizedBaselineCoreModel,
    FactorizedSpeechT5Decoder,
    _iter_non_null_modules,
)


class SharedTrunkSpeechT5Encoder(nn.Module):
    def __init__(
        self,
        *,
        config: object,
        shared_layer_norm: nn.Module,
        shared_embed_positions: nn.Module,
        private_layers: nn.ModuleList,
        shared_layers: nn.ModuleList,
        dropout_probability: float,
    ) -> None:
        super().__init__()
        self.config = config
        self.layerdrop = 0.0
        self.dropout_probability = float(dropout_probability)
        object.__setattr__(self, "_shared_layer_norm_ref", shared_layer_norm)
        object.__setattr__(self, "_shared_embed_positions_ref", shared_embed_positions)
        object.__setattr__(self, "_private_layers_ref", private_layers)
        object.__setattr__(self, "_shared_layers_ref", shared_layers)

    def _all_layers(self) -> tuple[nn.Module, ...]:
        return tuple(list(self._private_layers_ref) + list(self._shared_layers_ref))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
    ) -> tuple | BaseModelOutput:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if attention_mask is not None:
            attention_mask = _prepare_4d_attention_mask(attention_mask, hidden_states.dtype)

        hidden_states = self._shared_layer_norm_ref(hidden_states)
        hidden_states = F.dropout(hidden_states, p=self.dropout_probability, training=self.training)
        position_bias = self._shared_embed_positions_ref(hidden_states)

        layers = self._all_layers()
        synced_gpus = is_deepspeed_zero3_enabled() or is_fsdp_managed_module(self)
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None

        if head_mask is not None and head_mask.size()[0] != len(layers):
            raise ValueError(
                f"The head_mask should be specified for {len(layers)} layers, but it is for {head_mask.size()[0]}."
            )

        for idx, encoder_layer in enumerate(layers):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            skip_the_layer = False
            if self.training:
                dropout_probability = torch.rand([], device=hidden_states.device)
                skip_the_layer = bool(dropout_probability < self.layerdrop)

            if not skip_the_layer or synced_gpus:
                layer_outputs = encoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_bias=position_bias,
                    layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                    output_attentions=output_attentions,
                )
                hidden_states = layer_outputs[0]
            else:
                layer_outputs = (None, None)

            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, all_hidden_states, all_self_attentions] if v is not None)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
        )


class SharedTrunkBaselineCoreModel(FactorizedBaselineCoreModel):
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
        encoder_private_prefix_layers: int,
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
        self.encoder_private_prefix_layers = int(encoder_private_prefix_layers)
        super().__init__(
            asr_pretrained_model_name_or_path=asr_pretrained_model_name_or_path,
            asr_processor_name_or_path=asr_processor_name_or_path,
            tts_pretrained_model_name_or_path=tts_pretrained_model_name_or_path,
            tts_processor_name_or_path=tts_processor_name_or_path,
            official_base_repo_id=official_base_repo_id,
            official_base_checkpoint_file=official_base_checkpoint_file,
            shared_backbone_init_strategy=shared_backbone_init_strategy,
            shared_backbone_init_source=shared_backbone_init_source,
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
        self.shared_wrapped_encoder = self.shared_encoder_suffix
        self.metadata = build_model_metadata(
            row_name="shared_trunk_baseline_core",
            model_name="shared_trunk_baseline_core",
            sharing_regime="shared_trunk_baseline_core",
            shared_modules=(
                self.shared_encoder_layer_norm,
                self.shared_encoder_embed_positions,
                self.shared_encoder_suffix,
                self.shared_decoder_prefix,
            ),
            private_modules=_iter_non_null_modules(
                getattr(self.asr_model.speecht5.encoder, "prenet", None),
                getattr(self.asr_model.speecht5.decoder, "prenet", None),
                getattr(self.asr_model, "text_decoder_postnet", None),
                getattr(self.tts_model.speecht5.encoder, "prenet", None),
                getattr(self.tts_model.speecht5.decoder, "prenet", None),
                getattr(self.tts_model, "speech_decoder_prenet", None),
                getattr(self.tts_model, "speech_decoder_postnet", None),
                self.asr_private_encoder_prefix,
                self.tts_private_encoder_prefix,
                self.asr_private_decoder_suffix,
                self.tts_private_decoder_suffix,
                self.tts_speaker_embedding,
                self.tts_speaker_embedding_projection,
            ),
            has_acoustic_latent=False,
        )

    def _build_factorized_backbone(
        self,
        *,
        shared_backbone_init_strategy: str,
        shared_backbone_init_source: str,
    ) -> tuple[nn.Module, nn.ModuleList, nn.ModuleList, nn.ModuleList]:
        base_encoder, base_decoder = self._load_base_shared_decoder(
            shared_backbone_init_strategy=shared_backbone_init_strategy,
            shared_backbone_init_source=shared_backbone_init_source,
        )

        encoder_layers = list(base_encoder.layers)
        total_encoder_layers = len(encoder_layers)
        private_prefix_layers = int(self.encoder_private_prefix_layers)
        if private_prefix_layers <= 0 or private_prefix_layers >= total_encoder_layers:
            raise ValueError(
                "Shared-trunk baseline requires encoder_private_prefix_layers to leave both private and shared "
                f"encoder capacity, received encoder_private_prefix_layers={private_prefix_layers} "
                f"for total_encoder_layers={total_encoder_layers}."
            )

        self.shared_encoder_layer_norm = copy.deepcopy(base_encoder.layer_norm)
        self.shared_encoder_embed_positions = copy.deepcopy(base_encoder.embed_positions)
        self.shared_encoder_suffix = nn.ModuleList(copy.deepcopy(encoder_layers[private_prefix_layers:]))
        self.asr_private_encoder_prefix = nn.ModuleList(copy.deepcopy(encoder_layers[:private_prefix_layers]))
        self.tts_private_encoder_prefix = nn.ModuleList(copy.deepcopy(encoder_layers[:private_prefix_layers]))
        self.encoder_dropout_probability = float(getattr(base_encoder.dropout, "p", 0.0))

        decoder_layers = list(base_decoder.layers)
        total_decoder_layers = len(decoder_layers)
        shared_prefix_layers = int(self.decoder_shared_prefix_layers)
        if shared_prefix_layers <= 0 or shared_prefix_layers >= total_decoder_layers:
            raise ValueError(
                "Shared-trunk baseline requires decoder_shared_prefix_layers to leave both shared and private decoder "
                f"capacity, received decoder_shared_prefix_layers={shared_prefix_layers} for total_layers={total_decoder_layers}."
            )
        shared_prefix = nn.ModuleList(copy.deepcopy(decoder_layers[:shared_prefix_layers]))
        asr_private_suffix = nn.ModuleList(copy.deepcopy(decoder_layers[shared_prefix_layers:]))
        tts_private_suffix = nn.ModuleList(copy.deepcopy(decoder_layers[shared_prefix_layers:]))
        return nn.Identity(), shared_prefix, asr_private_suffix, tts_private_suffix

    def _attach_shared_wrapped_encoder(self, route_encoder: nn.Module) -> None:
        if route_encoder is self.asr_model.speecht5.encoder:
            private_layers = self.asr_private_encoder_prefix
            wrapper_attr_name = "asr_shared_trunk_encoder"
        elif route_encoder is self.tts_model.speecht5.encoder:
            private_layers = self.tts_private_encoder_prefix
            wrapper_attr_name = "tts_shared_trunk_encoder"
        else:
            raise ValueError("Shared-trunk baseline received an unknown route encoder")

        wrapped_encoder = SharedTrunkSpeechT5Encoder(
            config=route_encoder.wrapped_encoder.config,
            shared_layer_norm=self.shared_encoder_layer_norm,
            shared_embed_positions=self.shared_encoder_embed_positions,
            private_layers=private_layers,
            shared_layers=self.shared_encoder_suffix,
            dropout_probability=self.encoder_dropout_probability,
        )
        setattr(self, wrapper_attr_name, wrapped_encoder)
        route_encoder.wrapped_encoder = wrapped_encoder

    def _apply_freeze_policy(self) -> None:
        if not self.freeze_backbone:
            return
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        named_shared_modules = {
            "shared_encoder_layer_norm": self.shared_encoder_layer_norm,
            "shared_encoder_embed_positions": self.shared_encoder_embed_positions,
            "shared_encoder_suffix": self.shared_encoder_suffix,
            "shared_decoder_prefix": self.shared_decoder_prefix,
            "asr_private_encoder_prefix": self.asr_private_encoder_prefix,
            "tts_private_encoder_prefix": self.tts_private_encoder_prefix,
            "asr_private_decoder_suffix": self.asr_private_decoder_suffix,
            "tts_private_decoder_suffix": self.tts_private_decoder_suffix,
        }
        for module_name, module in named_shared_modules.items():
            if module_name in self.trainable_modules:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        for name, parameter in self.named_parameters():
            if any(name.startswith(prefix) for prefix in self.trainable_modules if prefix not in named_shared_modules):
                parameter.requires_grad_(True)
        if not any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError(
                "Shared-trunk baseline freeze_backbone=true left no trainable parameters. "
                f"Configured trainable_modules={self.trainable_modules!r} did not match the live model."
            )
