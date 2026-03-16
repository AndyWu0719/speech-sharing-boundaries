from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.data.batch_types import ASRBatch, TTSBatch
from src.models.unified.canonical_components import (
    DecoderBlockStack,
    EncoderBlockStack,
    SpeakerReferenceEncoder,
    SpeechInputAdapter,
    SpeechOutputHead,
    TextInputAdapter,
    TextOutputHead,
)
from src.models.unified.canonical_utils import (
    build_model_metadata,
    infer_speech_feature_lengths,
    lengths_to_padding_mask,
)


def _factory_kwargs(device: torch.device | str | None, dtype: torch.dtype | None) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if device is not None:
        kwargs["device"] = device
    if dtype is not None:
        kwargs["dtype"] = dtype
    return kwargs


class AcousticConditioner(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(d_model, d_model * 2, **_factory_kwargs(device, dtype)),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2, **_factory_kwargs(device, dtype)),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model, **_factory_kwargs(device, dtype)),
        )

    def forward(self, z_a: torch.Tensor) -> torch.Tensor:
        return self.network(z_a)


class CanonicalFactorizedContentOnlyModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        sample_rate_hz: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 80,
        d_model: int = 1024,
        ffn_dim: int = 4096,
        num_heads: int = 16,
        encoder_layers: int = 12,
        decoder_layers: int = 6,
        num_speakers: int = 9216,
        speaker_embedding_dim: int = 1024,
        max_text_positions: int = 512,
        max_speech_positions: int = 2048,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.row_name = "unified_factorized_content_only"
        self.model_name = "unified_factorized_content_only_300m"
        self.hop_length = hop_length
        shared_encoder_layers = max(1, encoder_layers - 3)
        shared_decoder_layers = max(1, decoder_layers - 3)
        acoustic_renderer_layers = max(1, decoder_layers - shared_decoder_layers - 1)

        self.speech_input = SpeechInputAdapter(
            sample_rate_hz=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            d_model=d_model,
            max_positions=max_speech_positions,
            device=device,
            dtype=dtype,
        )
        self.text_input = TextInputAdapter(
            vocab_size=vocab_size,
            d_model=d_model,
            max_positions=max_text_positions,
            device=device,
            dtype=dtype,
        )
        self.speech_encoder_edge = EncoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=1,
            device=device,
            dtype=dtype,
        )
        self.text_encoder_edge = EncoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=1,
            device=device,
            dtype=dtype,
        )
        self.shared_content_encoder = EncoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=shared_encoder_layers,
            device=device,
            dtype=dtype,
        )
        self.shared_content_decoder = DecoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=shared_decoder_layers,
            device=device,
            dtype=dtype,
        )
        self.text_decoder_tail = DecoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=1,
            device=device,
            dtype=dtype,
        )
        self.speaker_reference_encoder = SpeakerReferenceEncoder(
            num_speakers=num_speakers,
            speaker_embedding_dim=speaker_embedding_dim,
            n_mels=n_mels,
            d_model=d_model,
            device=device,
            dtype=dtype,
        )
        self.acoustic_conditioner = AcousticConditioner(
            d_model=d_model,
            device=device,
            dtype=dtype,
        )
        self.acoustic_renderer = DecoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=acoustic_renderer_layers,
            device=device,
            dtype=dtype,
        )
        self.text_output = TextOutputHead(
            d_model=d_model,
            vocab_size=vocab_size,
            device=device,
            dtype=dtype,
        )
        self.speech_output = SpeechOutputHead(
            d_model=d_model,
            n_mels=n_mels,
            device=device,
            dtype=dtype,
        )

        self.metadata = build_model_metadata(
            row_name=self.row_name,
            model_name=self.model_name,
            sharing_regime="factorized_content_only",
            shared_modules=[self.shared_content_encoder, self.shared_content_decoder],
            private_modules=[
                self.speech_input,
                self.text_input,
                self.speech_encoder_edge,
                self.text_encoder_edge,
                self.text_decoder_tail,
                self.speaker_reference_encoder,
                self.acoustic_conditioner,
                self.acoustic_renderer,
                self.text_output,
                self.speech_output,
            ],
            has_acoustic_latent=True,
        )

    def _encode_speech_content(self, batch: ASRBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        speech_states = self.speech_input(batch.audio)
        speech_lens = infer_speech_feature_lengths(
            batch.audio_lens,
            hop_length=self.hop_length,
            max_length=speech_states.shape[1],
        )
        speech_padding_mask = lengths_to_padding_mask(speech_lens, speech_states.shape[1])
        speech_edge = self.speech_encoder_edge(speech_states, padding_mask=speech_padding_mask)
        content_states = self.shared_content_encoder(speech_edge, padding_mask=speech_padding_mask)
        return content_states, speech_lens, speech_padding_mask

    def _encode_text_content(self, batch: TTSBatch) -> tuple[torch.Tensor, torch.Tensor]:
        text_states = self.text_input(batch.text_tokens)
        text_padding_mask = lengths_to_padding_mask(batch.text_lens, text_states.shape[1])
        text_edge = self.text_encoder_edge(text_states, padding_mask=text_padding_mask)
        content_states = self.shared_content_encoder(text_edge, padding_mask=text_padding_mask)
        return content_states, text_padding_mask

    def _expand_for_tts(self, encoded: torch.Tensor, target_frames: int) -> torch.Tensor:
        return F.interpolate(
            encoded.transpose(1, 2),
            size=target_frames,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)

    def forward_asr(self, batch: ASRBatch) -> dict[str, torch.Tensor]:
        content_states, speech_lens, speech_padding_mask = self._encode_speech_content(batch)
        z_c = self.shared_content_decoder(
            content_states,
            content_states,
            target_padding_mask=speech_padding_mask,
            memory_padding_mask=speech_padding_mask,
        )
        text_states = self.text_decoder_tail(
            z_c,
            content_states,
            target_padding_mask=speech_padding_mask,
            memory_padding_mask=speech_padding_mask,
        )
        logits = self.text_output(text_states)
        return {
            "logits": logits,
            "logit_lens": speech_lens.clamp(max=logits.shape[1]),
            "z_c": z_c,
            "encoder_states": content_states,
            "decoder_states": text_states,
        }

    def forward_tts(self, batch: TTSBatch) -> dict[str, torch.Tensor]:
        content_states, text_padding_mask = self._encode_text_content(batch)
        target_frames = int(batch.mel_lens.max().item())
        expanded = self._expand_for_tts(content_states, target_frames)
        mel_padding_mask = lengths_to_padding_mask(batch.mel_lens, target_frames)
        z_c = self.shared_content_decoder(
            expanded,
            content_states,
            target_padding_mask=mel_padding_mask,
            memory_padding_mask=text_padding_mask,
        )
        z_a = self.speaker_reference_encoder(
            speaker_id=batch.speaker_id,
            ref_mel=batch.ref_mel,
            ref_audio=batch.ref_audio,
        )
        acoustic_condition = self.acoustic_conditioner(z_a).unsqueeze(1)
        acoustic_states = self.acoustic_renderer(
            z_c + acoustic_condition,
            z_c,
            target_padding_mask=mel_padding_mask,
            memory_padding_mask=mel_padding_mask,
        )
        output = self.speech_output(acoustic_states)
        return output | {
            "z_c": z_c,
            "z_a": z_a,
            "encoder_states": content_states,
            "decoder_states": acoustic_states,
        }
