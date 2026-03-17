from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.unified.canonical_components import (
    DecoderBlockStack,
    EncoderBlockStack,
    SpeakerReferenceEncoder,
    SpeechOutputHead,
    TextInputAdapter,
)
from src.models.unified.canonical_utils import lengths_to_padding_mask, masked_mean


class TTSSpeechT5RepairModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        n_mels: int = 80,
        d_model: int = 640,
        ffn_dim: int = 2560,
        num_heads: int = 8,
        encoder_layers: int = 8,
        decoder_layers: int = 8,
        num_speakers: int = 10_000,
        speaker_embedding_dim: int = 256,
        max_text_positions: int = 512,
        max_speech_positions: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.max_speech_positions = max_speech_positions
        self.text_input = TextInputAdapter(
            vocab_size=vocab_size,
            d_model=d_model,
            max_positions=max_text_positions,
        )
        self.text_encoder = EncoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=encoder_layers,
            dropout=dropout,
        )
        self.speaker_reference_encoder = SpeakerReferenceEncoder(
            num_speakers=num_speakers,
            speaker_embedding_dim=speaker_embedding_dim,
            n_mels=n_mels,
            d_model=d_model,
        )
        self.decoder_prenet = nn.Sequential(
            nn.Linear(n_mels, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.decoder_position_embedding = nn.Embedding(max_speech_positions, d_model)
        self.decoder = DecoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=decoder_layers,
            dropout=dropout,
        )
        self.output_head = SpeechOutputHead(d_model=d_model, n_mels=n_mels)
        self.length_predictor = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        nn.init.zeros_(self.length_predictor[-1].weight)
        nn.init.constant_(self.length_predictor[-1].bias, 5.0)
        self.decoder_start_frame = nn.Parameter(torch.zeros(n_mels))

    def _encode_text(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        speaker_id: torch.Tensor,
        ref_audio: torch.Tensor | None,
        ref_mel: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        text_padding_mask = lengths_to_padding_mask(text_lens, max_length=text_tokens.shape[1])
        text_states = self.text_input(text_tokens)
        memory_states = self.text_encoder(text_states, padding_mask=text_padding_mask)
        speaker_condition = self.speaker_reference_encoder(
            speaker_id=speaker_id,
            ref_audio=ref_audio,
            ref_mel=ref_mel,
        )
        return memory_states, speaker_condition, text_padding_mask

    def _predict_mel_lens(
        self,
        *,
        memory_states: torch.Tensor,
        text_lens: torch.Tensor,
        speaker_condition: torch.Tensor,
        max_frames: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled_memory = masked_mean(memory_states, text_lens) + speaker_condition
        frames_per_token = F.softplus(self.length_predictor(pooled_memory)).squeeze(-1)
        predicted_mel_lens_float = (frames_per_token * text_lens.float()).clamp_min(text_lens.float())
        predicted_mel_lens_float = predicted_mel_lens_float.clamp_max(float(self.max_speech_positions))
        if max_frames is not None:
            predicted_mel_lens_float = predicted_mel_lens_float.clamp_max(float(max_frames))
        predicted_mel_lens = predicted_mel_lens_float.round().long().clamp_min(1)
        return predicted_mel_lens, predicted_mel_lens_float

    def _causal_mask(self, sequence_length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones(sequence_length, sequence_length, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def _prepare_decoder_states(
        self,
        *,
        decoder_mels: torch.Tensor,
        speaker_condition: torch.Tensor,
    ) -> torch.Tensor:
        if decoder_mels.shape[1] > self.max_speech_positions:
            raise ValueError(
                f"decoder sequence length {decoder_mels.shape[1]} exceeds max_speech_positions={self.max_speech_positions}"
            )
        decoder_states = self.decoder_prenet(decoder_mels)
        positions = torch.arange(decoder_states.shape[1], device=decoder_states.device)
        decoder_states = decoder_states + self.decoder_position_embedding(positions).unsqueeze(0)
        return decoder_states + speaker_condition.unsqueeze(1)

    def _shift_teacher_forcing_inputs(self, mel: torch.Tensor) -> torch.Tensor:
        shifted = torch.zeros_like(mel)
        shifted[:, 0, :] = self.decoder_start_frame.unsqueeze(0)
        if mel.shape[1] > 1:
            shifted[:, 1:, :] = mel[:, :-1, :]
        return shifted

    def _decode(
        self,
        *,
        decoder_inputs: torch.Tensor,
        decoder_lens: torch.Tensor | None,
        memory_states: torch.Tensor,
        text_padding_mask: torch.Tensor,
        speaker_condition: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        decoder_states = self._prepare_decoder_states(
            decoder_mels=decoder_inputs,
            speaker_condition=speaker_condition,
        )
        target_padding_mask = None
        if decoder_lens is not None:
            target_padding_mask = lengths_to_padding_mask(decoder_lens, max_length=decoder_inputs.shape[1])
        decoded_states = self.decoder(
            decoder_states,
            memory_states + speaker_condition.unsqueeze(1),
            target_attn_mask=self._causal_mask(decoder_inputs.shape[1], decoder_inputs.device),
            target_padding_mask=target_padding_mask,
            memory_padding_mask=text_padding_mask,
        )
        return self.output_head(decoded_states)

    def forward(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        mel_lens: torch.Tensor | None,
        speaker_id: torch.Tensor,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        mel: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del ref_audio_lens, ref_mel_lens
        if mel is None:
            raise ValueError("TTSSpeechT5RepairModel forward requires teacher-forcing mel targets")
        memory_states, speaker_condition, text_padding_mask = self._encode_text(
            text_tokens=text_tokens,
            text_lens=text_lens,
            speaker_id=speaker_id,
            ref_audio=ref_audio,
            ref_mel=ref_mel,
        )
        max_frames = None if mel_lens is None else int(mel_lens.max().item())
        predicted_mel_lens, predicted_mel_lens_float = self._predict_mel_lens(
            memory_states=memory_states,
            text_lens=text_lens,
            speaker_condition=speaker_condition,
            max_frames=max_frames,
        )
        output = self._decode(
            decoder_inputs=self._shift_teacher_forcing_inputs(mel),
            decoder_lens=mel_lens,
            memory_states=memory_states,
            text_padding_mask=text_padding_mask,
            speaker_condition=speaker_condition,
        )
        output.update(
            {
                "predicted_mel_lens": predicted_mel_lens,
                "predicted_mel_lens_float": predicted_mel_lens_float,
            }
        )
        return output

    def generate(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        speaker_id: torch.Tensor,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        max_frames: int | None = None,
    ) -> dict[str, torch.Tensor]:
        del ref_audio_lens, ref_mel_lens
        memory_states, speaker_condition, text_padding_mask = self._encode_text(
            text_tokens=text_tokens,
            text_lens=text_lens,
            speaker_id=speaker_id,
            ref_audio=ref_audio,
            ref_mel=ref_mel,
        )
        predicted_mel_lens, predicted_mel_lens_float = self._predict_mel_lens(
            memory_states=memory_states,
            text_lens=text_lens,
            speaker_condition=speaker_condition,
            max_frames=max_frames,
        )
        target_frames = int(predicted_mel_lens.max().item())
        target_frames = min(target_frames, self.max_speech_positions)
        start_frame = self.decoder_start_frame.view(1, 1, self.n_mels).to(text_tokens.device)
        start_frame = start_frame.expand(text_tokens.shape[0], 1, self.n_mels)
        generated_frames: list[torch.Tensor] = []

        for _ in range(target_frames):
            decoder_inputs = start_frame if not generated_frames else torch.cat([start_frame, *generated_frames], dim=1)
            decoded = self._decode(
                decoder_inputs=decoder_inputs,
                decoder_lens=None,
                memory_states=memory_states,
                text_padding_mask=text_padding_mask,
                speaker_condition=speaker_condition,
            )
            generated_frames.append(decoded["mel"][:, -1:, :])

        generated_mel = torch.cat(generated_frames, dim=1) if generated_frames else start_frame[:, :1, :]
        return {
            "mel": generated_mel,
            "predicted_mel_lens": predicted_mel_lens,
            "predicted_mel_lens_float": predicted_mel_lens_float,
        }
