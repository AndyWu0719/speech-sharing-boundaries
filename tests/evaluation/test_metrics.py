import pytest
import torch
import math

from src.evaluation.asr_metrics import compute_cer, compute_wer
from src.evaluation.tts_metrics import (
    compute_mel_l1,
    compute_mel_ssim,
    compute_waveform_objective_metrics,
    summarize_tts_intelligibility,
)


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


def test_mel_ssim_is_one_for_identical_mels() -> None:
    mel = torch.tensor(
        [
            [0.0, 0.1, 0.2],
            [0.1, 0.2, 0.3],
            [0.2, 0.3, 0.4],
        ]
    )

    assert compute_mel_ssim(mel, mel) == pytest.approx(1.0)


def test_tts_intelligibility_summary_normalizes_text_before_scoring() -> None:
    summary = summarize_tts_intelligibility(
        references=["Hello, WORLD!"],
        hypotheses=["hello world"],
        backend_name="torchaudio_wav2vec2_asr_base_960h",
    )

    assert summary["tts_asr_backend"] == "torchaudio_wav2vec2_asr_base_960h"
    assert summary["tts_asr_wer"] == pytest.approx(0.0)
    assert summary["tts_asr_cer"] == pytest.approx(0.0)


def test_waveform_objective_metrics_are_reported_for_identical_audio() -> None:
    waveform = torch.sin(torch.linspace(0.0, 25.12, steps=16_000)).unsqueeze(0)

    summary = compute_waveform_objective_metrics(
        predicted_waveforms=[waveform],
        reference_waveforms=[waveform],
        sample_rate_hz=16_000,
    )

    assert summary["tts_waveform_pesq"] >= 4.0
    assert summary["tts_stoi"] == pytest.approx(1.0, rel=1.0e-4)
    assert summary["tts_estoi"] == pytest.approx(1.0, rel=1.0e-4)
    assert summary["tts_mcd"] == pytest.approx(0.0, abs=1.0e-6)


def test_waveform_objective_metrics_fail_clearly_when_dependency_is_missing(monkeypatch) -> None:
    from src.evaluation import tts_metrics

    real_import_module = tts_metrics.importlib.import_module

    def _raising_import(name, *args, **kwargs):
        if name == "pesq":
            raise ImportError("missing pesq")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(tts_metrics.importlib, "import_module", _raising_import)

    waveform = torch.sin(torch.linspace(0.0, 12.56, steps=8_000)).unsqueeze(0)
    with pytest.raises(RuntimeError, match="pesq"):
        compute_waveform_objective_metrics(
            predicted_waveforms=[waveform],
            reference_waveforms=[waveform],
            sample_rate_hz=16_000,
        )


def test_waveform_objective_metrics_stay_finite_for_silent_prediction() -> None:
    reference = torch.sin(torch.linspace(0.0, 25.12, steps=16_000)).unsqueeze(0)
    prediction = torch.zeros_like(reference)

    summary = compute_waveform_objective_metrics(
        predicted_waveforms=[prediction],
        reference_waveforms=[reference],
        sample_rate_hz=16_000,
    )

    assert all(math.isfinite(float(summary[key])) for key in ("tts_waveform_pesq", "tts_stoi", "tts_estoi", "tts_mcd"))
