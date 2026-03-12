import pytest
import torch

from src.evaluation.asr_metrics import compute_cer, compute_wer
from src.evaluation.tts_metrics import compute_mel_l1


def test_wer_is_zero_for_exact_match() -> None:
    assert compute_wer(["shared content"], ["shared content"]) == pytest.approx(0.0)


def test_cer_tracks_character_edits() -> None:
    assert compute_cer(["abc"], ["adc"]) == pytest.approx(1.0 / 3.0)


def test_mel_l1_respects_sequence_lengths() -> None:
    prediction = torch.tensor(
        [
            [[0.0, 1.0], [0.0, 1.0]],
            [[1.0, 1.0], [1.0, 1.0]],
        ]
    )
    target = torch.zeros_like(prediction)
    mel_lens = torch.tensor([2, 1])

    value = compute_mel_l1(prediction, target, mel_lens)

    assert value == pytest.approx(2.0 / 3.0)
