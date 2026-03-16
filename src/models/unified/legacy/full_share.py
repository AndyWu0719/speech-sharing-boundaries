import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from src.data.batch_types import ASRBatch, TTSBatch


class FullShareModel(nn.Module):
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
        self.text_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.shared_trunk = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=encoder_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.ctc_head = nn.Linear(hidden_dim * 2, vocab_size)
        self.speaker_embedding = nn.Embedding(num_speakers, speaker_embedding_dim)
        self.speaker_projection = nn.Linear(speaker_embedding_dim, hidden_dim * 2)
        self.reference_mel_projection = nn.Linear(n_mels, hidden_dim * 2)
        self.reference_audio_projection = nn.Linear(1, hidden_dim * 2)
        self.condition_to_mel = nn.Linear(hidden_dim * 2, n_mels)
        self.mel_head = nn.Linear(hidden_dim * 2, n_mels)

    def _encode_speech(self, audio: torch.Tensor) -> torch.Tensor:
        features = torch.log(self.speech_frontend(audio).clamp_min(1e-5)).transpose(1, 2)
        projected = self.speech_projection(features)
        encoded, _ = self.shared_trunk(projected)
        return encoded

    def _encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.text_embedding(text_tokens)
        encoded, _ = self.shared_trunk(embedded)
        return encoded

    def _condition(self, batch: TTSBatch) -> torch.Tensor:
        condition = self.speaker_projection(self.speaker_embedding(batch.speaker_id))
        if batch.ref_mel is not None:
            condition = condition + self.reference_mel_projection(batch.ref_mel.mean(dim=1))
        if batch.ref_audio is not None:
            condition = condition + self.reference_audio_projection(batch.ref_audio.mean(dim=1, keepdim=True))
        return condition

    def _upsample(self, encoded: torch.Tensor, mel_lens: torch.Tensor) -> torch.Tensor:
        target_frames = int(mel_lens.max().item())
        return F.interpolate(encoded.transpose(1, 2), size=target_frames, mode="linear", align_corners=False).transpose(1, 2)

    def forward_asr(self, batch: ASRBatch) -> dict[str, torch.Tensor]:
        encoded = self._encode_speech(batch.audio)
        logits = self.ctc_head(encoded)
        logit_lens = torch.clamp(batch.audio_lens.div(self.hop_length, rounding_mode="floor") + 1, max=logits.shape[1])
        return {"logits": logits, "logit_lens": logit_lens, "z_shared": encoded}

    def forward_tts(self, batch: TTSBatch) -> dict[str, torch.Tensor]:
        encoded = self._encode_text(batch.text_tokens)
        expanded = self._upsample(encoded, batch.mel_lens)
        condition = self._condition(batch)
        if self.tts_condition_injection == "decoder_input":
            hidden = expanded + condition.unsqueeze(1)
            mel = self.mel_head(hidden)
        elif self.tts_condition_injection == "post_trunk":
            mel = self.mel_head(expanded) + self.condition_to_mel(condition).unsqueeze(1)
        else:
            raise ValueError(f"Unsupported tts_condition_injection: {self.tts_condition_injection}")
        return {"mel": mel, "z_shared": expanded}
