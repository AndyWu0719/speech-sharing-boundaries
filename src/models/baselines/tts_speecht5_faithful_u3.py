from __future__ import annotations

import math

import torch
from torch import nn

from src.models.baselines.speaker_embeddings import resolve_speaker_embeddings
from src.models.baselines.tts_speecht5_common import lengths_to_attention_mask, prepare_speecht5_spectrogram_labels


class TTSSpeechT5FaithfulU3Model(nn.Module):
    uses_continuous_speaker_conditioning = True
    uses_native_train_loss = True

    def __init__(
        self,
        *,
        vocab_size: int,
        n_mels: int = 80,
        hidden_size: int = 768,
        encoder_layers: int = 8,
        decoder_layers: int = 6,
        encoder_attention_heads: int = 12,
        decoder_attention_heads: int = 12,
        encoder_ffn_dim: int = 3072,
        decoder_ffn_dim: int = 3072,
        speaker_embedding_dim: int = 512,
        max_text_positions: int = 512,
        max_speech_positions: int = 2560,
        reduction_factor: int = 2,
        speech_decoder_prenet_layers: int = 2,
        speech_decoder_prenet_units: int = 256,
        speech_decoder_postnet_layers: int = 5,
        speech_decoder_postnet_units: int = 256,
        speech_decoder_prenet_dropout: float = 0.5,
        positional_dropout: float = 0.1,
        stop_threshold: float = 0.5,
        minlenratio: float = 0.0,
        maxlenratio: float = 20.0,
        use_guided_attention_loss: bool = True,
        guided_attention_loss_num_heads: int = 2,
        guided_attention_loss_sigma: float = 0.4,
        guided_attention_loss_scale: float = 10.0,
        speaker_embedding_backend: str = "wavlm_base_plus_sv",
        sample_rate_hz: int = 16_000,
    ) -> None:
        super().__init__()
        from transformers import SpeechT5Config, SpeechT5ForTextToSpeech

        self.speaker_embedding_dim = speaker_embedding_dim
        self.speaker_embedding_backend = speaker_embedding_backend
        self.stop_threshold = stop_threshold
        self.minlenratio = minlenratio
        self.maxlenratio = maxlenratio
        self.max_speech_positions = max_speech_positions
        self.sample_rate_hz = sample_rate_hz
        self.uses_guided_attention_loss = use_guided_attention_loss

        config = SpeechT5Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            encoder_attention_heads=encoder_attention_heads,
            decoder_attention_heads=decoder_attention_heads,
            encoder_ffn_dim=encoder_ffn_dim,
            decoder_ffn_dim=decoder_ffn_dim,
            speaker_embedding_dim=speaker_embedding_dim,
            max_text_positions=max_text_positions,
            max_speech_positions=max_speech_positions,
            num_mel_bins=n_mels,
            reduction_factor=reduction_factor,
            speech_decoder_prenet_layers=speech_decoder_prenet_layers,
            speech_decoder_prenet_units=speech_decoder_prenet_units,
            speech_decoder_postnet_layers=speech_decoder_postnet_layers,
            speech_decoder_postnet_units=speech_decoder_postnet_units,
            speech_decoder_prenet_dropout=speech_decoder_prenet_dropout,
            positional_dropout=positional_dropout,
            use_guided_attention_loss=use_guided_attention_loss,
            guided_attention_loss_num_heads=guided_attention_loss_num_heads,
            guided_attention_loss_sigma=guided_attention_loss_sigma,
            guided_attention_loss_scale=guided_attention_loss_scale,
            encoder_max_relative_position=160,
            decoder_max_relative_position=None,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        self.model = SpeechT5ForTextToSpeech(config)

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
                "U3 SpeechT5-faithful TTS requires ref_audio or cached speaker_embedding "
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

    def _resolve_generate_length_controls(self, *, text_sequence_length: int, max_frames: int | None) -> tuple[int, float, float]:
        frame_cap = self.max_speech_positions if max_frames is None else min(int(max_frames), self.max_speech_positions)
        if frame_cap <= 0:
            raise ValueError("U3 SpeechT5-faithful TTS generate requires a positive frame cap")
        reduction_factor = int(self.model.config.reduction_factor)
        decoder_step_cap = max(1, math.ceil(frame_cap / reduction_factor))
        effective_maxlenratio = min(
            float(self.maxlenratio),
            (decoder_step_cap * reduction_factor) / max(int(text_sequence_length), 1),
        )
        effective_minlenratio = min(float(self.minlenratio), effective_maxlenratio)
        return frame_cap, effective_minlenratio, effective_maxlenratio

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
            raise ValueError("U3 SpeechT5-faithful TTS forward requires mel and mel_lens")
        attention_mask = lengths_to_attention_mask(text_lens, max_length=text_tokens.shape[1])
        speaker_embeddings = self._speaker_embeddings(
            speaker_embedding=speaker_embedding,
            ref_audio=ref_audio,
            ref_audio_lens=ref_audio_lens,
            device=text_tokens.device,
        )
        outputs = self.model(
            input_ids=text_tokens,
            attention_mask=attention_mask,
            speaker_embeddings=speaker_embeddings,
            labels=prepare_speecht5_spectrogram_labels(
                mel,
                mel_lens,
                reduction_factor=int(self.model.config.reduction_factor),
            ),
            return_dict=True,
        )
        return {
            "mel": outputs.spectrogram[:, : mel.shape[1], :],
            "loss": outputs.loss if outputs.loss is not None else torch.zeros((), device=text_tokens.device),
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
        attention_mask = lengths_to_attention_mask(text_lens, max_length=text_tokens.shape[1])
        speaker_embeddings = self._speaker_embeddings(
            speaker_embedding=speaker_embedding,
            ref_audio=ref_audio,
            ref_audio_lens=ref_audio_lens,
            device=text_tokens.device,
        )
        frame_cap, effective_minlenratio, effective_maxlenratio = self._resolve_generate_length_controls(
            text_sequence_length=text_tokens.shape[1],
            max_frames=max_frames,
        )
        spectrograms, lengths = self.model.generate(
            text_tokens,
            attention_mask=attention_mask,
            speaker_embeddings=speaker_embeddings,
            threshold=self.stop_threshold,
            minlenratio=effective_minlenratio,
            maxlenratio=effective_maxlenratio,
            return_output_lengths=True,
        )
        predicted_mel_lens = torch.tensor(lengths, dtype=torch.long, device=text_tokens.device)
        spectrograms = spectrograms[:, :frame_cap, :]
        predicted_mel_lens = predicted_mel_lens.clamp_max(frame_cap)
        return {
            "mel": spectrograms,
            "predicted_mel_lens": predicted_mel_lens,
        }
