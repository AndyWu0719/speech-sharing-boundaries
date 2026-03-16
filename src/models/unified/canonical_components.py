from __future__ import annotations

import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from src.models.unified.canonical_utils import masked_mean


def _factory_kwargs(device: torch.device | str | None, dtype: torch.dtype | None) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if device is not None:
        kwargs["device"] = device
    if dtype is not None:
        kwargs["dtype"] = dtype
    return kwargs


def _position_ids(length: int, max_positions: int, device: torch.device) -> torch.Tensor:
    if length > max_positions:
        raise ValueError(f"sequence length {length} exceeds max_positions={max_positions}")
    return torch.arange(length, device=device)


class SpeechFrontend(nn.Module):
    def __init__(
        self,
        *,
        sample_rate_hz: int,
        n_fft: int,
        hop_length: int,
        win_length: int,
        n_mels: int,
    ) -> None:
        super().__init__()
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        features = self.mel_spectrogram(audio).clamp_min(1.0e-5).log()
        return features.transpose(1, 2)


class SpeechInputAdapter(nn.Module):
    def __init__(
        self,
        *,
        sample_rate_hz: int,
        n_fft: int,
        hop_length: int,
        win_length: int,
        n_mels: int,
        d_model: int,
        max_positions: int = 2048,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs = _factory_kwargs(device, dtype)
        self.max_positions = max_positions
        self.frontend = SpeechFrontend(
            sample_rate_hz=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
        )
        self.prenet = nn.Sequential(
            nn.Linear(n_mels, d_model * 2, **factory_kwargs),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model, **factory_kwargs),
            nn.LayerNorm(d_model, **factory_kwargs),
        )
        self.position_embedding = nn.Embedding(max_positions, d_model, **factory_kwargs)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        features = self.frontend(audio)
        states = self.prenet(features)
        positions = _position_ids(states.shape[1], self.max_positions, states.device)
        return states + self.position_embedding(positions).unsqueeze(0)


class TextInputAdapter(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        max_positions: int = 512,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs = _factory_kwargs(device, dtype)
        self.max_positions = max_positions
        self.token_embedding = nn.Embedding(vocab_size, d_model, **factory_kwargs)
        self.prenet = nn.Sequential(
            nn.Linear(d_model, d_model * 2, **factory_kwargs),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model, **factory_kwargs),
            nn.LayerNorm(d_model, **factory_kwargs),
        )
        self.position_embedding = nn.Embedding(max_positions, d_model, **factory_kwargs)

    def forward(self, text_tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.token_embedding(text_tokens)
        states = self.prenet(embedded)
        positions = _position_ids(states.shape[1], self.max_positions, states.device)
        return states + self.position_embedding(positions).unsqueeze(0)


class EncoderBlockStack(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int,
        dropout: float = 0.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs = _factory_kwargs(device, dtype)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    dim_feedforward=ffn_dim,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                    norm_first=True,
                    **factory_kwargs,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, **factory_kwargs)

    def forward(self, states: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden = states
        for layer in self.layers:
            hidden = layer(hidden, src_key_padding_mask=padding_mask)
        return self.final_norm(hidden)


class DecoderBlockStack(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int,
        dropout: float = 0.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs = _factory_kwargs(device, dtype)
        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    dim_feedforward=ffn_dim,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                    norm_first=True,
                    **factory_kwargs,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, **factory_kwargs)

    def forward(
        self,
        target_states: torch.Tensor,
        memory_states: torch.Tensor,
        *,
        target_attn_mask: torch.Tensor | None = None,
        target_padding_mask: torch.Tensor | None = None,
        memory_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = target_states
        for layer in self.layers:
            hidden = layer(
                hidden,
                memory_states,
                tgt_mask=target_attn_mask,
                tgt_key_padding_mask=target_padding_mask,
                memory_key_padding_mask=memory_padding_mask,
            )
        return self.final_norm(hidden)


class SpeakerReferenceEncoder(nn.Module):
    def __init__(
        self,
        *,
        num_speakers: int,
        speaker_embedding_dim: int,
        n_mels: int,
        d_model: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs = _factory_kwargs(device, dtype)
        self.speaker_embedding = nn.Embedding(num_speakers, speaker_embedding_dim, **factory_kwargs)
        self.speaker_projection = nn.Linear(speaker_embedding_dim, d_model, **factory_kwargs)
        self.reference_mel_projection = nn.Sequential(
            nn.Linear(n_mels, d_model * 2, **factory_kwargs),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model, **factory_kwargs),
        )
        self.reference_audio_projection = nn.Sequential(
            nn.Linear(1, d_model * 2, **factory_kwargs),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model, **factory_kwargs),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(d_model, **factory_kwargs),
            nn.Linear(d_model, d_model * 2, **factory_kwargs),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model, **factory_kwargs),
        )

    def forward(
        self,
        *,
        speaker_id: torch.Tensor,
        ref_mel: torch.Tensor | None = None,
        ref_audio: torch.Tensor | None = None,
    ) -> torch.Tensor:
        condition = self.speaker_projection(self.speaker_embedding(speaker_id))
        if ref_mel is not None:
            ref_mel_lens = torch.full(
                (ref_mel.shape[0],),
                ref_mel.shape[1],
                dtype=torch.long,
                device=ref_mel.device,
            )
            condition = condition + self.reference_mel_projection(masked_mean(ref_mel, ref_mel_lens))
        if ref_audio is not None:
            ref_audio_summary = ref_audio.mean(dim=1, keepdim=True)
            condition = condition + self.reference_audio_projection(ref_audio_summary)
        return self.fusion(condition)


class TextOutputHead(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        vocab_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(d_model, vocab_size, **_factory_kwargs(device, dtype))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.projection(states)


class SpeechOutputHead(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        n_mels: int,
        postnet_layers: int = 5,
        postnet_kernel_size: int = 5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs = _factory_kwargs(device, dtype)
        self.mel_projection = nn.Linear(d_model, n_mels, **factory_kwargs)
        self.stop_projection = nn.Linear(d_model, 1, **factory_kwargs)

        postnet_layers_list: list[nn.Module] = []
        input_channels = n_mels
        for _ in range(postnet_layers - 1):
            postnet_layers_list.append(
                nn.Conv1d(
                    input_channels,
                    d_model,
                    kernel_size=postnet_kernel_size,
                    padding=postnet_kernel_size // 2,
                    **factory_kwargs,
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
                **factory_kwargs,
            )
        )
        self.postnet = nn.Sequential(*postnet_layers_list)

    def forward(self, states: torch.Tensor) -> dict[str, torch.Tensor]:
        base_mel = self.mel_projection(states)
        refined_mel = self.postnet(base_mel.transpose(1, 2)).transpose(1, 2)
        stop_logits = self.stop_projection(states).squeeze(-1)
        return {
            "mel": base_mel + refined_mel,
            "stop_logits": stop_logits,
            "mel_residual": refined_mel,
        }
