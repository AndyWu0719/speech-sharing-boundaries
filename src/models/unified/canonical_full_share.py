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


class CanonicalFullShareModel(nn.Module):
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
        tts_condition_injection: str = "decoder_input",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.row_name = "unified_full_share"
        self.model_name = "unified_full_share_300m"
        self.hop_length = hop_length
        self.tts_condition_injection = tts_condition_injection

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
        self.shared_encoder = EncoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=encoder_layers,
            device=device,
            dtype=dtype,
        )
        self.shared_decoder = DecoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=decoder_layers,
            device=device,
            dtype=dtype,
        )
        self.text_output = TextOutputHead(
            d_model=d_model,
            vocab_size=vocab_size,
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
        self.speech_output = SpeechOutputHead(
            d_model=d_model,
            n_mels=n_mels,
            device=device,
            dtype=dtype,
        )

        self.metadata = build_model_metadata(
            row_name=self.row_name,
            model_name=self.model_name,
            sharing_regime="full_share",
            shared_modules=[self.shared_encoder, self.shared_decoder],
            private_modules=[
                self.speech_input,
                self.text_input,
                self.text_output,
                self.speaker_reference_encoder,
                self.speech_output,
            ],
            has_acoustic_latent=False,
        )

    def _encode_speech(self, batch: ASRBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        speech_states = self.speech_input(batch.audio)
        speech_lens = infer_speech_feature_lengths(
            batch.audio_lens,
            hop_length=self.hop_length,
            max_length=speech_states.shape[1],
        )
        speech_padding_mask = lengths_to_padding_mask(speech_lens, speech_states.shape[1])
        encoded = self.shared_encoder(speech_states, padding_mask=speech_padding_mask)
        return encoded, speech_lens, speech_padding_mask

    def _encode_text(self, batch: TTSBatch) -> tuple[torch.Tensor, torch.Tensor]:
        text_states = self.text_input(batch.text_tokens)
        text_padding_mask = lengths_to_padding_mask(batch.text_lens, text_states.shape[1])
        encoded = self.shared_encoder(text_states, padding_mask=text_padding_mask)
        return encoded, text_padding_mask

    def _expand_for_tts(self, encoded: torch.Tensor, target_frames: int) -> torch.Tensor:
        return F.interpolate(
            encoded.transpose(1, 2),
            size=target_frames,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)

    def forward_asr(self, batch: ASRBatch) -> dict[str, torch.Tensor]:
        encoded, speech_lens, speech_padding_mask = self._encode_speech(batch)
        decoded = self.shared_decoder(
            encoded,
            encoded,
            target_padding_mask=speech_padding_mask,
            memory_padding_mask=speech_padding_mask,
        )
        logits = self.text_output(decoded)
        return {
            "logits": logits,
            "logit_lens": speech_lens.clamp(max=logits.shape[1]),
            "encoder_states": encoded,
            "decoder_states": decoded,
        }

    def forward_tts(self, batch: TTSBatch) -> dict[str, torch.Tensor]:
        encoded, text_padding_mask = self._encode_text(batch)
        target_frames = int(batch.mel_lens.max().item())
        expanded = self._expand_for_tts(encoded, target_frames)
        condition = self.speaker_reference_encoder(
            speaker_id=batch.speaker_id,
            ref_mel=batch.ref_mel,
            ref_audio=batch.ref_audio,
        )
        if self.tts_condition_injection == "decoder_input":
            decoder_input = expanded + condition.unsqueeze(1)
        elif self.tts_condition_injection == "post_decoder":
            decoder_input = expanded
        else:
            raise ValueError(f"Unsupported tts_condition_injection: {self.tts_condition_injection}")

        mel_padding_mask = lengths_to_padding_mask(batch.mel_lens, target_frames)
        decoded = self.shared_decoder(
            decoder_input,
            encoded,
            target_padding_mask=mel_padding_mask,
            memory_padding_mask=text_padding_mask,
        )
        if self.tts_condition_injection == "post_decoder":
            decoded = decoded + condition.unsqueeze(1)

        output = self.speech_output(decoded)
        return output | {
            "encoder_states": encoded,
            "decoder_states": decoded,
            "condition": condition,
        }
