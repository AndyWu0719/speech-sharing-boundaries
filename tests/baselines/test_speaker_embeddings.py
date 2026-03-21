from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from src.models.baselines import speaker_embeddings as speaker_embeddings_module


def test_continuous_speaker_embeddings_pad_short_waveforms_before_wavlm_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_audio_lengths: list[int] = []

    class FakeFeatureExtractor:
        sampling_rate = 16_000

        def __call__(self, audio_examples, *, sampling_rate, return_tensors, padding):
            assert sampling_rate == 16_000
            assert return_tensors == "pt"
            assert padding is True
            captured_audio_lengths.extend(len(example) for example in audio_examples)
            max_length = max(len(example) for example in audio_examples)
            return {
                "input_values": torch.zeros(len(audio_examples), max_length),
                "attention_mask": torch.ones(len(audio_examples), max_length, dtype=torch.long),
            }

    class FakeSpeakerModel:
        def eval(self):
            return self

        def to(self, device):
            return self

        def __call__(self, *, input_values, attention_mask):
            del attention_mask
            return SimpleNamespace(embeddings=torch.ones(input_values.shape[0], 512, device=input_values.device))

    monkeypatch.setattr(
        speaker_embeddings_module,
        "_load_wavlm_base_plus_sv_backend",
        lambda: (FakeFeatureExtractor(), FakeSpeakerModel()),
    )

    embeddings = speaker_embeddings_module.compute_continuous_speaker_embeddings(
        ref_audio=torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32),
        ref_audio_lens=torch.tensor([3], dtype=torch.long),
        sample_rate_hz=16_000,
        backend_name="wavlm_base_plus_sv",
        target_dim=512,
        device=torch.device("cpu"),
    )

    assert embeddings.shape == (1, 512)
    assert captured_audio_lengths == [speaker_embeddings_module.MIN_WAVLM_SPEAKER_EMBEDDING_SAMPLES]
