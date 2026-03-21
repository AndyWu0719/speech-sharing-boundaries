from __future__ import annotations

from functools import lru_cache

import torch
from torch import nn

from src.data.tokenizer import GraphemeTokenizer
from src.models.baselines.speaker_embeddings import resolve_speaker_embeddings
from src.models.baselines.tts_speecht5_common import prepare_speecht5_spectrogram_labels


@lru_cache(maxsize=1)
def _load_external_speecht5_processor():
    from transformers import SpeechT5Processor

    return SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")


@lru_cache(maxsize=1)
def _load_external_speecht5_model():
    from transformers import SpeechT5ForTextToSpeech

    model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class SpeechT5ExternalControlModel(nn.Module):
    is_external_control = True
    uses_continuous_speaker_conditioning = True
    uses_guided_attention_loss = True

    def __init__(
        self,
        *,
        grapheme_tokenizer: GraphemeTokenizer,
        speaker_embedding_backend: str,
        speaker_embedding_dim: int = 512,
        stop_threshold: float = 0.5,
        minlenratio: float = 0.0,
        maxlenratio: float = 20.0,
        sample_rate_hz: int = 16_000,
    ) -> None:
        super().__init__()
        self.grapheme_tokenizer = grapheme_tokenizer
        self.speaker_embedding_backend = speaker_embedding_backend
        self.speaker_embedding_dim = speaker_embedding_dim
        self.stop_threshold = stop_threshold
        self.minlenratio = minlenratio
        self.maxlenratio = maxlenratio
        self.sample_rate_hz = sample_rate_hz

    def _tokenize_text(self, text_tokens: torch.Tensor, text_lens: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
        processor = _load_external_speecht5_processor()
        texts = [
            self.grapheme_tokenizer.decode(token_row[: int(length.item())].tolist())
            for token_row, length in zip(text_tokens.detach().cpu(), text_lens.detach().cpu(), strict=True)
        ]
        encoded = processor(text=texts, return_tensors="pt", padding=True)
        return {
            "input_ids": encoded["input_ids"].to(device),
            "attention_mask": encoded["attention_mask"].to(device),
        }

    def _speaker_embeddings(
        self,
        *,
        speaker_embedding: torch.Tensor | None,
        ref_audio: torch.Tensor | None,
        ref_audio_lens: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        if speaker_embedding is None and ref_audio is None:
            raise ValueError(
                "SpeechT5 external control evaluation requires ref_audio or cached speaker_embedding "
                "for continuous speaker conditioning"
            )
        return resolve_speaker_embeddings(
            speaker_embedding=speaker_embedding,
            ref_audio=ref_audio,
            ref_audio_lens=ref_audio_lens,
            sample_rate_hz=self.sample_rate_hz,
            backend_name=self.speaker_embedding_backend,
            target_dim=self.speaker_embedding_dim,
            device=device,
        )

    def forward(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        mel_lens: torch.Tensor | None,
        speaker_id: torch.Tensor,
        speaker_embedding: torch.Tensor | None = None,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        mel: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del speaker_id, ref_mel, ref_mel_lens
        if mel is None or mel_lens is None:
            raise ValueError("SpeechT5 external control teacher-forced evaluation requires mel and mel_lens")
        device = text_tokens.device
        encoded = self._tokenize_text(text_tokens, text_lens, device)
        speaker_embeddings = self._speaker_embeddings(
            speaker_embedding=speaker_embedding,
            ref_audio=ref_audio,
            ref_audio_lens=ref_audio_lens,
            device=device,
        )
        model = _load_external_speecht5_model().to(device)
        labels = prepare_speecht5_spectrogram_labels(
            mel,
            mel_lens,
            reduction_factor=int(model.config.reduction_factor),
        )
        outputs = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            speaker_embeddings=speaker_embeddings,
            labels=labels,
            return_dict=True,
        )
        return {
            "mel": outputs.spectrogram[:, : mel.shape[1], :],
            "loss": outputs.loss if outputs.loss is not None else torch.zeros((), device=device),
        }

    def generate(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        speaker_id: torch.Tensor,
        speaker_embedding: torch.Tensor | None = None,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        max_frames: int | None = None,
    ) -> dict[str, torch.Tensor]:
        del speaker_id, ref_mel, ref_mel_lens
        device = text_tokens.device
        encoded = self._tokenize_text(text_tokens, text_lens, device)
        speaker_embeddings = self._speaker_embeddings(
            speaker_embedding=speaker_embedding,
            ref_audio=ref_audio,
            ref_audio_lens=ref_audio_lens,
            device=device,
        )
        model = _load_external_speecht5_model().to(device)
        spectrograms, lengths = model.generate(
            encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            speaker_embeddings=speaker_embeddings,
            threshold=self.stop_threshold,
            minlenratio=self.minlenratio,
            maxlenratio=self.maxlenratio,
            return_output_lengths=True,
        )
        predicted_mel_lens = torch.tensor(lengths, dtype=torch.long, device=device)
        if max_frames is not None:
            capped_frames = int(max_frames)
            spectrograms = spectrograms[:, :capped_frames, :]
            predicted_mel_lens = predicted_mel_lens.clamp_max(capped_frames)
        return {
            "mel": spectrograms,
            "predicted_mel_lens": predicted_mel_lens,
        }
