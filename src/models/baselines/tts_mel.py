import torch
import torch.nn.functional as F
from torch import nn


class TTSMelModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_mels: int = 80,
        hidden_dim: int = 96,
        encoder_layers: int = 1,
        num_speakers: int = 512,
        speaker_embedding_dim: int = 32,
        use_reference_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.use_reference_encoder = use_reference_encoder
        self.text_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.text_encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=encoder_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.speaker_embedding = nn.Embedding(num_speakers, speaker_embedding_dim)
        self.speaker_projection = nn.Linear(speaker_embedding_dim, hidden_dim * 2)
        self.reference_mel_projection = nn.Linear(n_mels, hidden_dim * 2)
        self.reference_audio_projection = nn.Linear(1, hidden_dim * 2)
        self.mel_head = nn.Linear(hidden_dim * 2, n_mels)
        self.length_head = nn.Linear(hidden_dim * 2, 1)
        nn.init.zeros_(self.length_head.weight)
        nn.init.constant_(self.length_head.bias, 6.0)

    def _condition(
        self,
        speaker_id: torch.Tensor,
        ref_audio: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        condition = self.speaker_projection(self.speaker_embedding(speaker_id))
        if self.use_reference_encoder and ref_mel is not None:
            condition = condition + self.reference_mel_projection(ref_mel.mean(dim=1))
        if self.use_reference_encoder and ref_audio is not None:
            condition = condition + self.reference_audio_projection(ref_audio.mean(dim=1, keepdim=True))
        return condition

    def _predict_mel_lens(
        self,
        encoded: torch.Tensor,
        text_lens: torch.Tensor,
        condition: torch.Tensor,
        max_frames: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_text = encoded.shape[1]
        mask = torch.arange(max_text, device=encoded.device).unsqueeze(0) < text_lens.unsqueeze(1)
        pooled = (encoded * mask.unsqueeze(-1)).sum(dim=1) / text_lens.unsqueeze(1).clamp_min(1)
        predicted_frames_per_token = torch.nn.functional.softplus(self.length_head(pooled + condition)).squeeze(-1)
        predicted_lens_float = (predicted_frames_per_token * text_lens.float()).clamp_min(text_lens.float())
        if max_frames is not None:
            predicted_lens_float = predicted_lens_float.clamp_max(float(max_frames))
        predicted_lens = predicted_lens_float.round().long().clamp_min(1)
        return predicted_lens, predicted_lens_float

    def _expand_to_frames(self, encoded: torch.Tensor, target_frames: int) -> torch.Tensor:
        encoded_time_major = encoded.transpose(1, 2)
        return torch.nn.functional.interpolate(
            encoded_time_major,
            size=target_frames,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)

    def forward(
        self,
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
        del ref_audio_lens, ref_mel_lens, mel
        embedded = self.text_embedding(text_tokens)
        encoded, _ = self.text_encoder(embedded)
        condition = self._condition(speaker_id, ref_audio=ref_audio, ref_mel=ref_mel)
        predicted_mel_lens, predicted_mel_lens_float = self._predict_mel_lens(
            encoded,
            text_lens=text_lens,
            condition=condition,
            max_frames=None if mel_lens is None else int(mel_lens.max().item()),
        )
        target_frames = int(predicted_mel_lens.max().item()) if mel_lens is None else int(mel_lens.max().item())
        expanded = self._expand_to_frames(encoded, target_frames)
        hidden = expanded + condition.unsqueeze(1)
        return {
            "mel": self.mel_head(hidden),
            "predicted_mel_lens": predicted_mel_lens,
            "predicted_mel_lens_float": predicted_mel_lens_float,
        }

    def generate(
        self,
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
        embedded = self.text_embedding(text_tokens)
        encoded, _ = self.text_encoder(embedded)
        condition = self._condition(speaker_id, ref_audio=ref_audio, ref_mel=ref_mel)
        predicted_mel_lens, predicted_mel_lens_float = self._predict_mel_lens(
            encoded,
            text_lens=text_lens,
            condition=condition,
            max_frames=max_frames,
        )
        expanded = self._expand_to_frames(encoded, int(predicted_mel_lens.max().item()))
        hidden = expanded + condition.unsqueeze(1)
        return {
            "mel": self.mel_head(hidden),
            "predicted_mel_lens": predicted_mel_lens,
            "predicted_mel_lens_float": predicted_mel_lens_float,
        }
