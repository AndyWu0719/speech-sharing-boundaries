from __future__ import annotations

import math

import torch
from torch import nn

from src.models.unified.canonical_components import (
    DecoderBlockStack,
    EncoderBlockStack,
    SpeakerReferenceEncoder,
    TextInputAdapter,
)
from src.models.unified.canonical_utils import lengths_to_padding_mask


def _ceil_div(value: torch.Tensor | int, divisor: int) -> torch.Tensor | int:
    if isinstance(value, int):
        return (value + divisor - 1) // divisor
    return torch.div(value + divisor - 1, divisor, rounding_mode="floor")


class ReductionSpeechOutputHead(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        n_mels: int,
        reduction_factor: int,
        postnet_layers: int = 5,
        postnet_kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.reduction_factor = reduction_factor
        self.mel_projection = nn.Linear(d_model, n_mels * reduction_factor)
        self.stop_projection = nn.Linear(d_model, 1)

        postnet_layers_list: list[nn.Module] = []
        input_channels = n_mels
        for _ in range(postnet_layers - 1):
            postnet_layers_list.append(
                nn.Conv1d(
                    input_channels,
                    d_model,
                    kernel_size=postnet_kernel_size,
                    padding=postnet_kernel_size // 2,
                )
            )
            postnet_layers_list.append(nn.GELU())
            input_channels = d_model
        postnet_layers_list.append(
            nn.Conv1d(
                input_channels,
                n_mels,
                kernel_size=postnet_kernel_size,
                padding=postnet_kernel_size // 2,
            )
        )
        self.postnet = nn.Sequential(*postnet_layers_list)

    def forward(self, states: torch.Tensor) -> dict[str, torch.Tensor]:
        grouped_mel = self.mel_projection(states)
        batch_size, decoder_steps, _ = grouped_mel.shape
        base_mel = grouped_mel.view(batch_size, decoder_steps, self.reduction_factor, self.n_mels).reshape(
            batch_size, decoder_steps * self.reduction_factor, self.n_mels
        )
        refined_mel = self.postnet(base_mel.transpose(1, 2)).transpose(1, 2)
        stop_logits = self.stop_projection(states).squeeze(-1)
        return {
            "grouped_mel": grouped_mel,
            "mel": base_mel + refined_mel,
            "mel_residual": refined_mel,
            "stop_logits": stop_logits,
        }


class TTSSpeechT5RepairU2Model(nn.Module):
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
        max_speech_positions: int = 2560,
        reduction_factor: int = 2,
        stop_threshold: float = 0.5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if reduction_factor <= 0:
            raise ValueError("reduction_factor must be positive")
        self.n_mels = n_mels
        self.reduction_factor = reduction_factor
        self.max_speech_positions = max_speech_positions
        self.max_decoder_steps = int(_ceil_div(max_speech_positions, reduction_factor))
        self.stop_threshold = stop_threshold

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
            nn.Linear(n_mels * reduction_factor, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.decoder_position_embedding = nn.Embedding(self.max_decoder_steps, d_model)
        self.decoder = DecoderBlockStack(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=decoder_layers,
            dropout=dropout,
        )
        self.output_head = ReductionSpeechOutputHead(
            d_model=d_model,
            n_mels=n_mels,
            reduction_factor=reduction_factor,
        )
        self.decoder_start_frame = nn.Parameter(torch.zeros(n_mels * reduction_factor))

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

    def _causal_mask(self, sequence_length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones(sequence_length, sequence_length, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def _group_mels(self, mel: torch.Tensor, mel_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        decoder_step_lens = _ceil_div(mel_lens, self.reduction_factor)
        max_decoder_steps = int(decoder_step_lens.max().item())
        if max_decoder_steps > self.max_decoder_steps:
            raise ValueError(
                f"decoder step length {max_decoder_steps} exceeds max_decoder_steps={self.max_decoder_steps} "
                f"(max_speech_positions={self.max_speech_positions}, reduction_factor={self.reduction_factor})"
            )
        required_frames = max_decoder_steps * self.reduction_factor
        if mel.shape[1] < required_frames:
            mel = torch.nn.functional.pad(mel, (0, 0, 0, required_frames - mel.shape[1]))
        grouped_mels = mel[:, :required_frames, :].reshape(
            mel.shape[0], max_decoder_steps, self.reduction_factor * self.n_mels
        )
        return grouped_mels, decoder_step_lens

    def _prepare_decoder_states(
        self,
        *,
        decoder_groups: torch.Tensor,
        speaker_condition: torch.Tensor,
    ) -> torch.Tensor:
        if decoder_groups.shape[1] > self.max_decoder_steps:
            raise ValueError(
                f"decoder step length {decoder_groups.shape[1]} exceeds max_decoder_steps={self.max_decoder_steps} "
                f"(max_speech_positions={self.max_speech_positions}, reduction_factor={self.reduction_factor})"
            )
        decoder_states = self.decoder_prenet(decoder_groups)
        positions = torch.arange(decoder_states.shape[1], device=decoder_states.device)
        decoder_states = decoder_states + self.decoder_position_embedding(positions).unsqueeze(0)
        return decoder_states + speaker_condition.unsqueeze(1)

    def _shift_teacher_forcing_inputs(self, grouped_mels: torch.Tensor) -> torch.Tensor:
        shifted = torch.zeros_like(grouped_mels)
        shifted[:, 0, :] = self.decoder_start_frame.unsqueeze(0)
        if grouped_mels.shape[1] > 1:
            shifted[:, 1:, :] = grouped_mels[:, :-1, :]
        return shifted

    def _decode(
        self,
        *,
        decoder_groups: torch.Tensor,
        decoder_step_lens: torch.Tensor | None,
        memory_states: torch.Tensor,
        text_padding_mask: torch.Tensor,
        speaker_condition: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        decoder_states = self._prepare_decoder_states(
            decoder_groups=decoder_groups,
            speaker_condition=speaker_condition,
        )
        target_padding_mask = None
        if decoder_step_lens is not None:
            target_padding_mask = lengths_to_padding_mask(decoder_step_lens, max_length=decoder_groups.shape[1])
        decoded_states = self.decoder(
            decoder_states,
            memory_states + speaker_condition.unsqueeze(1),
            target_attn_mask=self._causal_mask(decoder_groups.shape[1], decoder_groups.device),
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
        if mel is None or mel_lens is None:
            raise ValueError("TTSSpeechT5RepairU2Model forward requires mel and mel_lens for teacher forcing")
        memory_states, speaker_condition, text_padding_mask = self._encode_text(
            text_tokens=text_tokens,
            text_lens=text_lens,
            speaker_id=speaker_id,
            ref_audio=ref_audio,
            ref_mel=ref_mel,
        )
        grouped_mels, decoder_step_lens = self._group_mels(mel, mel_lens)
        output = self._decode(
            decoder_groups=self._shift_teacher_forcing_inputs(grouped_mels),
            decoder_step_lens=decoder_step_lens,
            memory_states=memory_states,
            text_padding_mask=text_padding_mask,
            speaker_condition=speaker_condition,
        )
        output["mel"] = output["mel"][:, : mel.shape[1], :]
        output["decoder_step_lens"] = decoder_step_lens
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
        target_frames = self.max_speech_positions if max_frames is None else min(int(max_frames), self.max_speech_positions)
        target_steps = max(1, int(_ceil_div(target_frames, self.reduction_factor)))
        start_group = self.decoder_start_frame.view(1, 1, -1).to(text_tokens.device)
        start_group = start_group.expand(text_tokens.shape[0], 1, start_group.shape[-1])
        generated_groups: list[torch.Tensor] = []
        stop_step_count = torch.full(
            (text_tokens.shape[0],),
            target_steps,
            dtype=torch.long,
            device=text_tokens.device,
        )
        finished = torch.zeros(text_tokens.shape[0], dtype=torch.bool, device=text_tokens.device)

        for step_index in range(target_steps):
            decoder_groups = start_group if not generated_groups else torch.cat([start_group, *generated_groups], dim=1)
            decoded = self._decode(
                decoder_groups=decoder_groups,
                decoder_step_lens=None,
                memory_states=memory_states,
                text_padding_mask=text_padding_mask,
                speaker_condition=speaker_condition,
            )
            next_group = decoded["grouped_mel"][:, -1:, :]
            generated_groups.append(next_group)
            stop_probabilities = torch.sigmoid(decoded["stop_logits"][:, -1])
            newly_finished = (~finished) & (stop_probabilities >= self.stop_threshold)
            stop_step_count[newly_finished] = step_index + 1
            finished = finished | newly_finished
            if bool(finished.all()):
                break

        grouped_mel = torch.cat(generated_groups, dim=1)
        expanded_mel = grouped_mel.view(
            grouped_mel.shape[0],
            grouped_mel.shape[1] * self.reduction_factor,
            self.n_mels,
        )
        predicted_mel_lens = (stop_step_count * self.reduction_factor).clamp_max(target_frames)
        return {
            "mel": expanded_mel,
            "predicted_mel_lens": predicted_mel_lens,
            "stop_step_count": stop_step_count,
        }
