import math
import sys
from types import SimpleNamespace

import pytest
import torch

from src.evaluation.asr_metrics import compute_cer, compute_wer
from src.evaluation.tts_metrics import (
    _load_speecht5_hifigan_vocoder,
    compute_mel_l1,
    compute_mel_ssim,
    compute_waveform_objective_metrics,
    render_mels_to_waveforms,
    summarize_generated_tts_outputs,
    summarize_tts_intelligibility,
    transcribe_waveforms_with_asr_backend,
)


def test_wer_is_zero_for_exact_match() -> None:
    assert compute_wer(["shared content"], ["shared content"]) == pytest.approx(0.0)


def test_cer_tracks_character_edits() -> None:
    assert compute_cer(["abc"], ["adc"]) == pytest.approx(1.0 / 3.0)


def test_cer_matches_huggingface_jiwer_whitespace_semantics() -> None:
    assert compute_cer(["  abc  "], ["abc"]) == pytest.approx(0.0)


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


def test_waveform_objective_metrics_reports_progress(monkeypatch) -> None:
    progress_updates: list[tuple[int, int]] = []

    monkeypatch.setattr(
        "src.evaluation.tts_metrics._compute_single_waveform_metric_bundle",
        lambda metric_input: (4.0, 1.0, 1.0, 0.0),
    )

    waveforms = [torch.sin(torch.linspace(0.0, 12.56, steps=8_000)).unsqueeze(0) for _ in range(3)]
    summary = compute_waveform_objective_metrics(
        predicted_waveforms=waveforms,
        reference_waveforms=waveforms,
        sample_rate_hz=16_000,
        num_workers=1,
        progress_callback=lambda completed, total: progress_updates.append((completed, total)),
    )

    assert summary["tts_waveform_pesq"] == pytest.approx(4.0)
    assert progress_updates == [(1, 3), (2, 3), (3, 3)]


def test_waveform_objective_metrics_uses_spawn_context_for_parallel_workers(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeExecutor:
        def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=(), *, max_tasks_per_child=None):
            del initializer, initargs, max_tasks_per_child
            captured["max_workers"] = max_workers
            captured["start_method"] = None if mp_context is None else mp_context.get_start_method()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, fn, items, chunksize=1):
            del fn
            captured["chunksize"] = chunksize
            for _ in items:
                yield (4.0, 1.0, 1.0, 0.0)

    monkeypatch.setattr("src.evaluation.tts_metrics.ProcessPoolExecutor", FakeExecutor)

    waveforms = [torch.sin(torch.linspace(0.0, 12.56, steps=8_000)).unsqueeze(0) for _ in range(2)]
    summary = compute_waveform_objective_metrics(
        predicted_waveforms=waveforms,
        reference_waveforms=waveforms,
        sample_rate_hz=16_000,
        num_workers=2,
    )

    assert summary["tts_waveform_pesq"] == pytest.approx(4.0)
    assert captured["max_workers"] == 2
    assert captured["start_method"] == "spawn"


def test_render_mels_to_waveforms_supports_hifigan_backend(monkeypatch) -> None:
    class FakeVocoder:
        def __call__(self, mel: torch.Tensor) -> torch.Tensor:
            assert mel.shape == (1, 80, 6)
            return torch.ones(1, 1, 512)

    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_hifigan_v3_ljspeech_vocoder",
        lambda: FakeVocoder(),
        raising=False,
    )

    waveforms = render_mels_to_waveforms(
        [torch.zeros(6, 80)],
        sample_rate_hz=22_050,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend_name="hifigan_v3_ljspeech",
        waveform_backend_name="hifigan_v3_ljspeech",
    )

    assert len(waveforms) == 1
    assert tuple(waveforms[0].shape) == (1, 512)


def test_render_mels_to_waveforms_supports_speecht5_hifigan_backend(monkeypatch) -> None:
    class FakeVocoder:
        def __call__(self, mel: torch.Tensor) -> torch.Tensor:
            assert mel.shape == (1, 6, 80)
            return torch.ones(1, 512)

    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_speecht5_hifigan_vocoder",
        lambda **kwargs: FakeVocoder(),
        raising=False,
    )

    waveforms = render_mels_to_waveforms(
        [torch.zeros(6, 80)],
        sample_rate_hz=16_000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend_name="speecht5_tts",
        waveform_backend_name="speecht5_hifigan",
    )

    assert len(waveforms) == 1
    assert tuple(waveforms[0].shape) == (1, 512)


def test_render_mels_to_waveforms_batches_speecht5_hifigan_backend(monkeypatch) -> None:
    seen_shapes: list[tuple[int, int, int]] = []

    class FakeVocoder:
        def __call__(self, mel: torch.Tensor) -> torch.Tensor:
            seen_shapes.append(tuple(mel.shape))
            return torch.ones(mel.shape[0], 512)

    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_speecht5_hifigan_vocoder",
        lambda **kwargs: FakeVocoder(),
        raising=False,
    )

    waveforms = render_mels_to_waveforms(
        [torch.zeros(6, 80), torch.zeros(6, 80)],
        sample_rate_hz=16_000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend_name="speecht5_tts",
        waveform_backend_name="speecht5_hifigan",
    )

    assert len(waveforms) == 2
    assert all(tuple(waveform.shape) == (1, 512) for waveform in waveforms)
    assert seen_shapes == [(2, 6, 80)]


def test_render_mels_to_waveforms_respects_max_batch_size_for_speecht5_hifigan(monkeypatch) -> None:
    seen_shapes: list[tuple[int, int, int]] = []

    class FakeVocoder:
        def __call__(self, mel: torch.Tensor) -> torch.Tensor:
            seen_shapes.append(tuple(mel.shape))
            return torch.ones(mel.shape[0], 512)

    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_speecht5_hifigan_vocoder",
        lambda **kwargs: FakeVocoder(),
        raising=False,
    )

    waveforms = render_mels_to_waveforms(
        [torch.zeros(6, 80), torch.zeros(6, 80), torch.zeros(6, 80)],
        sample_rate_hz=16_000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend_name="speecht5_tts",
        waveform_backend_name="speecht5_hifigan",
        max_batch_size=2,
    )

    assert len(waveforms) == 3
    assert all(tuple(waveform.shape) == (1, 512) for waveform in waveforms)
    assert seen_shapes == [(2, 6, 80), (1, 6, 80)]


def test_render_mels_to_waveforms_moves_speecht5_hifigan_vocoder_to_requested_device(monkeypatch) -> None:
    seen_devices: list[torch.device] = []

    class FakeVocoder:
        def to(self, device):
            seen_devices.append(device)
            return self

        def __call__(self, mel: torch.Tensor) -> torch.Tensor:
            return torch.ones(mel.shape[0], 512, device=mel.device)

    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_speecht5_hifigan_vocoder",
        lambda **kwargs: FakeVocoder(),
        raising=False,
    )

    waveforms = render_mels_to_waveforms(
        [torch.zeros(6, 80)],
        sample_rate_hz=16_000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend_name="speecht5_tts",
        waveform_backend_name="speecht5_hifigan",
        device=torch.device("cpu"),
    )

    assert len(waveforms) == 1
    assert seen_devices == [torch.device("cpu")]


def test_load_speecht5_hifigan_vocoder_honors_local_files_only_and_cache_dir(monkeypatch) -> None:
    seen: dict[str, object] = {}

    class FakeVocoder:
        def eval(self):
            return self

    class FakeSpeechT5HifiGan:
        @classmethod
        def from_pretrained(cls, repo_id: str, *, local_files_only: bool = False, cache_dir=None):
            seen["repo_id"] = repo_id
            seen["local_files_only"] = local_files_only
            seen["cache_dir"] = cache_dir
            return FakeVocoder()

    _load_speecht5_hifigan_vocoder.cache_clear()
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(SpeechT5HifiGan=FakeSpeechT5HifiGan))

    vocoder = _load_speecht5_hifigan_vocoder(local_files_only=True, cache_dir="/tmp/hf-cache")

    assert isinstance(vocoder, FakeVocoder)
    assert seen == {
        "repo_id": "microsoft/speecht5_hifigan",
        "local_files_only": True,
        "cache_dir": "/tmp/hf-cache",
    }


def test_transcribe_waveforms_with_asr_backend_batches_and_uses_requested_device(monkeypatch) -> None:
    seen_devices: list[torch.device] = []
    seen_batch_shapes: list[tuple[int, int]] = []

    class FakeAsrModel:
        def to(self, device):
            seen_devices.append(device)
            return self

        def eval(self):
            return self

        def __call__(self, input_values: torch.Tensor):
            seen_batch_shapes.append(tuple(input_values.shape))
            emissions = torch.zeros(input_values.shape[0], 4, 3, device=input_values.device)
            emissions[:, :, 1] = 1.0
            return emissions, None

    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_torchaudio_wav2vec2_backend",
        lambda: (FakeAsrModel(), 16_000, ("<blk>", "A", "B")),
        raising=False,
    )

    hypotheses = transcribe_waveforms_with_asr_backend(
        [torch.ones(1, 12), torch.ones(1, 8)],
        sample_rate_hz=16_000,
        backend_name="torchaudio_wav2vec2_asr_base_960h",
        device=torch.device("cpu"),
        batch_size=1,
    )

    assert hypotheses == ["a", "a"]
    assert seen_devices == [torch.device("cpu")]
    assert seen_batch_shapes == [(1, 12), (1, 8)]


def test_render_mels_to_waveforms_with_griffin_lim_handles_short_mels() -> None:
    waveforms = render_mels_to_waveforms(
        [torch.zeros(1, 80)],
        sample_rate_hz=22_050,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend_name="hifigan_v3_ljspeech",
        waveform_backend_name="griffin_lim",
    )

    assert len(waveforms) == 1
    assert waveforms[0].shape[0] == 1
    assert waveforms[0].shape[1] > 0


def test_summarize_generated_tts_outputs_fast_profile_skips_waveform_objective_metrics(monkeypatch) -> None:
    render_calls: list[int] = []

    def fake_render(
        trimmed_mels,
        sample_rate_hz,
        n_fft,
        hop_length,
        win_length,
        n_mels,
        mel_backend_name,
        waveform_backend_name,
        device=None,
        speecht5_local_files_only=True,
        speecht5_cache_dir=None,
        max_batch_size=None,
    ):
        del (
            sample_rate_hz,
            n_fft,
            hop_length,
            win_length,
            n_mels,
            mel_backend_name,
            waveform_backend_name,
            device,
            speecht5_local_files_only,
            speecht5_cache_dir,
            max_batch_size,
        )
        render_calls.append(len(trimmed_mels))
        return [torch.ones(1, 512) for _ in trimmed_mels]

    monkeypatch.setattr("src.evaluation.tts_metrics.render_mels_to_waveforms", fake_render)
    monkeypatch.setattr(
        "src.evaluation.tts_metrics.transcribe_waveforms_with_asr_backend",
        lambda waveforms, sample_rate_hz, backend_name, device=None, batch_size=8: ["shared content" for _ in waveforms],
    )
    monkeypatch.setattr(
        "src.evaluation.tts_metrics.compute_waveform_objective_metrics",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("fast profile should skip waveform objective metrics")),
    )

    summary = summarize_generated_tts_outputs(
        predicted_mels=[torch.zeros(6, 80)],
        reference_mels=[torch.zeros(6, 80)],
        references=["shared content"],
        sample_rate_hz=16_000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend_name="speecht5_tts",
        waveform_backend_name="speecht5_hifigan",
        asr_backend_name="debug_constant_blank_asr",
        eval_profile="fast",
    )

    assert render_calls == [1]
    assert summary["tts_eval_profile"] == "fast"
    assert summary["tts_asr_backend"] == "debug_constant_blank_asr"
    assert "tts_waveform_pesq" not in summary
    assert "tts_stoi" not in summary
    assert "tts_estoi" not in summary
    assert "tts_mcd" not in summary
