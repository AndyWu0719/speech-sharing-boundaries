import torch
import torchaudio
from torch import nn


class ASRCTCModel(nn.Module):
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
    ) -> None:
        super().__init__()
        self.hop_length = hop_length
        self.frontend = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
        )
        self.input_projection = nn.Linear(n_mels, hidden_dim)
        self.encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=encoder_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.ctc_head = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, audio: torch.Tensor, audio_lens: torch.Tensor) -> dict[str, torch.Tensor]:
        features = torch.log(self.frontend(audio).clamp_min(1e-5)).transpose(1, 2)
        projected = self.input_projection(features)
        encoded, _ = self.encoder(projected)
        logits = self.ctc_head(encoded)
        logit_lens = torch.clamp(audio_lens.div(self.hop_length, rounding_mode="floor") + 1, max=logits.shape[1])
        return {"logits": logits, "logit_lens": logit_lens}
