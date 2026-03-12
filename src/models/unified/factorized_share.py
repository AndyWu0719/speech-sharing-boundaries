import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from src.data.batch_types import ASRBatch, TTSBatch
from src.losses.factorization import gradient_reversal


class FactorizedShareModel(nn.Module):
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
        acoustic_dim: int = 32,
        num_speakers: int = 512,
        speaker_embedding_dim: int = 32,
        tts_condition_injection: str = "decoder_input",
        grl_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.hop_length = hop_length
        self.acoustic_dim = acoustic_dim
        self.tts_condition_injection = tts_condition_injection
        self.grl_scale = grl_scale
        self.speech_frontend = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
        )
        self.speech_projection = nn.Linear(n_mels, hidden_dim)
        self.speech_encoder = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=encoder_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.text_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.text_encoder = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=encoder_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.content_projection = nn.Linear(hidden_dim * 2, hidden_dim)
        self.acoustic_projection = nn.Linear(hidden_dim * 2, acoustic_dim)
        self.shared_trunk = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.ctc_head = nn.Linear(hidden_dim * 2, vocab_size)
        self.speaker_embedding = nn.Embedding(num_speakers, speaker_embedding_dim)
        self.speaker_projection = nn.Linear(speaker_embedding_dim, acoustic_dim)
        self.reference_mel_projection = nn.Linear(n_mels, acoustic_dim)
        self.reference_audio_projection = nn.Linear(1, acoustic_dim)
        self.acoustic_to_hidden = nn.Linear(acoustic_dim, hidden_dim * 2)
        self.acoustic_to_mel = nn.Linear(acoustic_dim, n_mels)
        self.mel_head = nn.Linear(hidden_dim * 2, n_mels)
        self.zc_speaker_head = nn.Linear(hidden_dim, num_speakers)
        self.za_speaker_head = nn.Linear(acoustic_dim, num_speakers)
        self.f0_head = nn.Linear(acoustic_dim, 1)
        self.energy_head = nn.Linear(acoustic_dim, 1)

    def _masked_mean(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        max_length = values.shape[1]
        mask = torch.arange(max_length, device=values.device).unsqueeze(0) < lengths.unsqueeze(1)
        weighted = values * mask.unsqueeze(-1)
        return weighted.sum(dim=1) / lengths.unsqueeze(1).clamp_min(1)

    def _encode_speech(self, batch: ASRBatch) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.log(self.speech_frontend(batch.audio).clamp_min(1e-5)).transpose(1, 2)
        projected = self.speech_projection(features)
        encoded, _ = self.speech_encoder(projected)
        logit_lens = torch.clamp(batch.audio_lens.div(self.hop_length, rounding_mode="floor") + 1, max=encoded.shape[1])
        return encoded, logit_lens

    def _encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.text_embedding(text_tokens)
        encoded, _ = self.text_encoder(embedded)
        return encoded

    def _acoustic_condition(self, batch: TTSBatch) -> torch.Tensor:
        condition = self.speaker_projection(self.speaker_embedding(batch.speaker_id))
        if batch.ref_mel is not None:
            condition = condition + self.reference_mel_projection(batch.ref_mel.mean(dim=1))
        if batch.ref_audio is not None:
            condition = condition + self.reference_audio_projection(batch.ref_audio.mean(dim=1, keepdim=True))
        return condition

    def forward_asr(self, batch: ASRBatch) -> dict[str, torch.Tensor]:
        encoded, logit_lens = self._encode_speech(batch)
        z_c = self.content_projection(encoded)
        z_a_seq = self.acoustic_projection(encoded)
        trunk_hidden, _ = self.shared_trunk(z_c)
        pooled_z_c = self._masked_mean(z_c, logit_lens)
        pooled_z_a = self._masked_mean(z_a_seq, logit_lens)
        logits = self.ctc_head(trunk_hidden)
        return {
            "logits": logits,
            "logit_lens": logit_lens,
            "z_c": z_c,
            "z_a": pooled_z_a,
            "speaker_logits_zc": self.zc_speaker_head(gradient_reversal(pooled_z_c, self.grl_scale)),
            "speaker_logits_za": self.za_speaker_head(pooled_z_a),
            "f0_prediction": self.f0_head(pooled_z_a).squeeze(-1),
            "energy_prediction": self.energy_head(pooled_z_a).squeeze(-1),
        }

    def forward_tts(self, batch: TTSBatch) -> dict[str, torch.Tensor]:
        encoded = self._encode_text(batch.text_tokens)
        z_c = self.content_projection(encoded)
        trunk_hidden, _ = self.shared_trunk(z_c)
        expanded = F.interpolate(
            trunk_hidden.transpose(1, 2),
            size=int(batch.mel_lens.max().item()),
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)
        z_a = self._acoustic_condition(batch)
        if self.tts_condition_injection == "decoder_input":
            mel = self.mel_head(expanded + self.acoustic_to_hidden(z_a).unsqueeze(1))
        elif self.tts_condition_injection == "post_trunk":
            mel = self.mel_head(expanded) + self.acoustic_to_mel(z_a).unsqueeze(1)
        else:
            raise ValueError(f"Unsupported tts_condition_injection: {self.tts_condition_injection}")
        return {"mel": mel, "z_c": z_c, "z_a": z_a}
