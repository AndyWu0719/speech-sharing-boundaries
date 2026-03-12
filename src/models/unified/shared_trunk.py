import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from src.data.batch_types import ASRBatch, TTSBatch


class SharedTrunkModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        sample_rate_hz: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 80,
        hidden_dim: int = 96,
        encoder_layers: int = 1,
        num_speakers: int = 512,
        speaker_embedding_dim: int = 32,
        tts_condition_injection: str = "decoder_input",
    ) -> None:
        super().__init__()
        self.hop_length = hop_length
        self.tts_condition_injection = tts_condition_injection
        self.speech_frontend = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
        )
        self.speech_projection = nn.Linear(n_mels, hidden_dim)
        self.speech_front = nn.GRU(hidden_dim, hidden_dim, num_layers=encoder_layers, batch_first=True)
        self.text_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.text_front = nn.GRU(hidden_dim, hidden_dim, num_layers=encoder_layers, batch_first=True)
        self.shared_trunk = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.ctc_head = nn.Linear(hidden_dim * 2, vocab_size)
        self.mel_head = nn.Linear(hidden_dim * 2, n_mels)
        self.speaker_embedding = nn.Embedding(num_speakers, speaker_embedding_dim)
        self.speaker_projection = nn.Linear(speaker_embedding_dim, hidden_dim * 2)
        self.reference_mel_projection = nn.Linear(n_mels, hidden_dim * 2)
        self.reference_audio_projection = nn.Linear(1, hidden_dim * 2)
        self.condition_to_mel = nn.Linear(hidden_dim * 2, n_mels)
        self.length_head = nn.Linear(hidden_dim * 2, 1)
        nn.init.zeros_(self.length_head.weight)
        nn.init.constant_(self.length_head.bias, 6.0)

    def _shared_encode(self, sequence: torch.Tensor, front: nn.GRU) -> torch.Tensor:
        front_hidden, _ = front(sequence)
        trunk_hidden, _ = self.shared_trunk(front_hidden)
        return trunk_hidden

    def _condition(self, batch: TTSBatch) -> torch.Tensor:
        condition = self.speaker_projection(self.speaker_embedding(batch.speaker_id))
        if batch.ref_mel is not None:
            condition = condition + self.reference_mel_projection(batch.ref_mel.mean(dim=1))
        if batch.ref_audio is not None:
            condition = condition + self.reference_audio_projection(batch.ref_audio.mean(dim=1, keepdim=True))
        return condition

    def _predict_mel_lens(self, encoded: torch.Tensor, text_lens: torch.Tensor, condition: torch.Tensor, max_frames: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        max_text = encoded.shape[1]
        mask = torch.arange(max_text, device=encoded.device).unsqueeze(0) < text_lens.unsqueeze(1)
        pooled = (encoded * mask.unsqueeze(-1)).sum(dim=1) / text_lens.unsqueeze(1).clamp_min(1)
        predicted_frames_per_token = torch.nn.functional.softplus(self.length_head(pooled + condition)).squeeze(-1)
        predicted_lens_float = (predicted_frames_per_token * text_lens.float()).clamp_min(text_lens.float())
        if max_frames is not None:
            predicted_lens_float = predicted_lens_float.clamp_max(float(max_frames))
        predicted_lens = predicted_lens_float.round().long().clamp_min(1)
        return predicted_lens, predicted_lens_float

    def _generate_tts(self, batch: TTSBatch, mel_lens: torch.Tensor | None) -> dict[str, torch.Tensor]:
        encoded = self._shared_encode(self.text_embedding(batch.text_tokens), self.text_front)
        condition = self._condition(batch)
        predicted_mel_lens, predicted_mel_lens_float = self._predict_mel_lens(
            encoded,
            text_lens=batch.text_lens,
            condition=condition,
            max_frames=None if mel_lens is None else int(mel_lens.max().item()),
        )
        target_frames = int(predicted_mel_lens.max().item()) if mel_lens is None else int(mel_lens.max().item())
        expanded = F.interpolate(encoded.transpose(1, 2), size=target_frames, mode="linear", align_corners=False).transpose(1, 2)
        if self.tts_condition_injection == "decoder_input":
            mel = self.mel_head(expanded + condition.unsqueeze(1))
        elif self.tts_condition_injection == "post_trunk":
            mel = self.mel_head(expanded) + self.condition_to_mel(condition).unsqueeze(1)
        else:
            raise ValueError(f"Unsupported tts_condition_injection: {self.tts_condition_injection}")
        return {
            "mel": mel,
            "z_c": expanded,
            "predicted_mel_lens": predicted_mel_lens,
            "predicted_mel_lens_float": predicted_mel_lens_float,
        }

    def forward_asr(self, batch: ASRBatch) -> dict[str, torch.Tensor]:
        features = torch.log(self.speech_frontend(batch.audio).clamp_min(1e-5)).transpose(1, 2)
        encoded = self._shared_encode(self.speech_projection(features), self.speech_front)
        logits = self.ctc_head(encoded)
        logit_lens = torch.clamp(batch.audio_lens.div(self.hop_length, rounding_mode="floor") + 1, max=logits.shape[1])
        return {"logits": logits, "logit_lens": logit_lens, "z_c": encoded}

    def forward_tts(self, batch: TTSBatch) -> dict[str, torch.Tensor]:
        return self._generate_tts(batch, mel_lens=batch.mel_lens)

    def generate_tts(self, batch: TTSBatch, max_frames: int | None = None) -> dict[str, torch.Tensor]:
        return self._generate_tts(batch, mel_lens=None if max_frames is None else torch.full_like(batch.text_lens, max_frames))
