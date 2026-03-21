from dataclasses import fields

import pytest
import torch

from src.data.batch_types import ASRBatch, TTSBatch, UnifiedStepOutput


def test_asr_batch_field_contract_is_frozen() -> None:
    assert [field.name for field in fields(ASRBatch)] == [
        "audio",
        "audio_lens",
        "text_tokens",
        "text_lens",
        "texts",
    ]


def test_tts_batch_field_contract_is_frozen() -> None:
    assert [field.name for field in fields(TTSBatch)] == [
        "text_tokens",
        "text_lens",
        "mel",
        "mel_lens",
        "speaker_id",
        "speaker_embedding",
        "texts",
        "ref_audio",
        "ref_audio_lens",
        "ref_mel",
        "ref_mel_lens",
    ]


def test_unified_step_output_defaults_to_empty_artifacts() -> None:
    output = UnifiedStepOutput(losses={"total": 1.0}, metrics={"cer": 0.1})

    assert output.losses == {"total": 1.0}
    assert output.metrics == {"cer": 0.1}
    assert output.artifacts == {}


def test_tts_batch_allows_missing_reference_conditioning() -> None:
    batch = TTSBatch(
        text_tokens=torch.zeros(1, 2),
        text_lens=torch.tensor([2]),
        mel=torch.zeros(1, 3, 80),
        mel_lens=torch.tensor([3]),
        speaker_id=torch.tensor([0]),
    )

    assert batch.ref_audio is None
    assert batch.ref_mel is None
    assert batch.speaker_embedding is None


def test_tts_batch_allows_cached_speaker_embeddings_without_reference_audio() -> None:
    speaker_embedding = torch.zeros(1, 512)
    batch = TTSBatch(
        text_tokens=torch.zeros(1, 2),
        text_lens=torch.tensor([2]),
        mel=torch.zeros(1, 3, 80),
        mel_lens=torch.tensor([3]),
        speaker_id=torch.tensor([0]),
        speaker_embedding=speaker_embedding,
    )

    assert batch.speaker_embedding is speaker_embedding


@pytest.mark.parametrize(
    ("ref_audio", "ref_mel"),
    [
        (torch.zeros(1, 160), None),
        (None, torch.zeros(1, 4, 80)),
    ],
)
def test_tts_batch_allows_exactly_one_reference_source(
    ref_audio: torch.Tensor | None,
    ref_mel: torch.Tensor | None,
) -> None:
    batch = TTSBatch(
        text_tokens=torch.zeros(1, 2),
        text_lens=torch.tensor([2]),
        mel=torch.zeros(1, 3, 80),
        mel_lens=torch.tensor([3]),
        speaker_id=torch.tensor([0]),
        ref_audio=ref_audio,
        ref_audio_lens=None if ref_audio is None else torch.tensor([ref_audio.shape[-1]]),
        ref_mel=ref_mel,
        ref_mel_lens=None if ref_mel is None else torch.tensor([ref_mel.shape[1]]),
    )

    assert batch.ref_audio is ref_audio
    assert batch.ref_mel is ref_mel


def test_tts_batch_rejects_both_reference_audio_and_mel() -> None:
    with pytest.raises(ValueError, match="exactly one of ref_audio or ref_mel may be provided"):
        TTSBatch(
            text_tokens=torch.zeros(1, 2),
            text_lens=torch.tensor([2]),
            mel=torch.zeros(1, 3, 80),
            mel_lens=torch.tensor([3]),
            speaker_id=torch.tensor([0]),
            ref_audio=torch.zeros(1, 160),
            ref_audio_lens=torch.tensor([160]),
            ref_mel=torch.zeros(1, 4, 80),
            ref_mel_lens=torch.tensor([4]),
        )
