import math
import struct
import wave
from pathlib import Path

from hydra import compose, initialize_config_dir
import torch
from torch import nn

from src.data.batch_types import ASRBatch, TTSBatch
from src.data.collators import ASRBatchMetadata, ASRCollatorOutput, TTSBatchMetadata, TTSCollatorOutput
from src.tasks.unified_task import UnifiedTask, run_unified_evaluation


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _write_wav(path: Path, sample_rate: int, duration_s: float, frequency_hz: float) -> None:
    num_samples = int(sample_rate * duration_s)
    amplitude = 0.2
    frames = bytearray()
    for sample_index in range(num_samples):
        value = amplitude * math.sin(2.0 * math.pi * frequency_hz * sample_index / sample_rate)
        frames.extend(struct.pack("<h", int(value * 32767.0)))

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(bytes(frames))


def _build_tiny_librispeech(root: Path) -> Path:
    entries = [
        ("19", "198", "19-198-0000", "Shared content", 180.0, 0.35),
        ("20", "199", "20-199-0000", "Different speaker", 250.0, 0.38),
    ]
    for speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in entries:
        split_dir = root / "train-clean-100" / speaker_id / chapter_id
        transcript_path = split_dir / f"{speaker_id}-{chapter_id}.trans.txt"
        _write_wav(split_dir / f"{utterance_id}.wav", 16000, duration_s, frequency_hz)
        transcript_path.write_text(f"{utterance_id} {text}\n")
    return root


def _build_tiny_libritts(root: Path) -> Path:
    entries = [
        ("41", "12", "41_12_000001", "Factorized sharing works", 220.0, 0.30),
        ("42", "15", "42_15_000001", "Mel targets stay simple", 330.0, 0.33),
    ]
    for speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in entries:
        utterance_dir = root / "train-clean-100" / speaker_id / chapter_id
        _write_wav(utterance_dir / f"{utterance_id}.wav", 24000, duration_s, frequency_hz)
        (utterance_dir / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def _build_unified_checkpoint_cfg(tmp_path: Path, *overrides: str):
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "unified_eval.pt"
    artifact_root = tmp_path / "artifacts"
    cfg = compose_config(
        "task=unified_shared_trunk",
        "data=unified_librispeech_libritts",
        "model=unified_shared_trunk",
        "experiment=unified_staged",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.asr.batch_size=2",
        "data.asr.num_workers=0",
        "data.tts.batch_size=2",
        "data.tts.num_workers=0",
        "data.asr.split=train-clean-100",
        "data.tts.split=train-clean-100",
        f"data.asr.dataset_root={asr_root}",
        f"data.tts.dataset_root={tts_root}",
        "model.hidden_dim=48",
        "model.encoder_layers=1",
        "model.speaker_embedding_dim=16",
        "model.num_speakers=64",
        "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
        *overrides,
    )
    task = UnifiedTask(cfg)
    model = task.build_model()
    torch.save(
        {
            "task_name": str(cfg.task.name),
            "model_name": str(cfg.model.name),
            "completed_steps": 3,
            "last_loss": 0.5,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
        },
        checkpoint_path,
    )
    return cfg, artifact_root


def test_unified_eval_defaults_keep_asr_beam_metrics_and_tts_artifacts(monkeypatch, tmp_path: Path) -> None:
    cfg, _ = _build_unified_checkpoint_cfg(tmp_path)
    calls: dict[str, bool] = {"artifacts": False}

    def _fake_save_tts_artifacts(**kwargs):
        calls["artifacts"] = True
        return 2

    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", _fake_save_tts_artifacts)
    monkeypatch.setattr(
        "src.tasks.unified_task.summarize_generated_tts_outputs",
        lambda **kwargs: {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.0,
            "tts_asr_cer": 0.0,
            "tts_mel_ssim": 1.0,
            "tts_waveform_pesq": 4.5,
            "tts_stoi": 1.0,
            "tts_estoi": 1.0,
            "tts_mcd": 0.0,
        },
    )

    summary = run_unified_evaluation(cfg)

    assert "asr_beam_non_empty_rate" in summary
    assert "asr_beam_wer" in summary
    assert "asr_beam_cer" in summary
    assert calls["artifacts"] is True
    assert summary["tts_artifact_count"] == 2.0


def test_unified_eval_reports_dataset_metadata_and_reference_contract(monkeypatch, tmp_path: Path) -> None:
    cfg, _ = _build_unified_checkpoint_cfg(tmp_path, "+experiment.eval_modalities=tts")

    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", lambda **kwargs: 0)
    monkeypatch.setattr(
        "src.tasks.unified_task.summarize_generated_tts_outputs",
        lambda **kwargs: {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.0,
            "tts_asr_cer": 0.0,
            "tts_mel_ssim": 1.0,
            "tts_waveform_pesq": 4.5,
            "tts_stoi": 1.0,
            "tts_estoi": 1.0,
            "tts_mcd": 0.0,
        },
    )

    summary = run_unified_evaluation(cfg)

    assert summary["tts_eval_dataset_name"] == "libritts"
    assert summary["tts_eval_split"] == "train-clean-100"
    assert summary["tts_reference_mode"] == "none"
    assert summary["tts_reference_splits"] == "train-clean-100"


def test_unified_eval_modalities_tts_skips_asr_dataloader(monkeypatch, tmp_path: Path) -> None:
    cfg, _ = _build_unified_checkpoint_cfg(tmp_path, "+experiment.eval_modalities=tts")

    def _unexpected_asr_loader(self):
        raise AssertionError("ASR eval dataloader should be skipped in TTS-only eval mode")

    monkeypatch.setattr(UnifiedTask, "build_asr_eval_dataloader", _unexpected_asr_loader)

    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", lambda **kwargs: 0)
    monkeypatch.setattr(
        "src.tasks.unified_task.summarize_generated_tts_outputs",
        lambda **kwargs: {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.0,
            "tts_asr_cer": 0.0,
            "tts_mel_ssim": 1.0,
            "tts_waveform_pesq": 4.5,
            "tts_stoi": 1.0,
            "tts_estoi": 1.0,
            "tts_mcd": 0.0,
        },
    )

    summary = run_unified_evaluation(cfg)

    assert "tts_mel_l1" in summary
    assert "asr_ctc_loss" not in summary
    assert "asr_beam_wer" not in summary


def test_unified_eval_can_skip_beam_metrics(monkeypatch, tmp_path: Path) -> None:
    cfg, _ = _build_unified_checkpoint_cfg(
        tmp_path,
        "+experiment.eval_modalities=asr",
        "+experiment.compute_asr_beam_metrics=false",
    )

    def _unexpected_beam_decode(*args, **kwargs):
        raise AssertionError("Beam decode should be skipped when compute_asr_beam_metrics=false")

    monkeypatch.setattr("src.tasks.unified_task.ctc_beam_decode", _unexpected_beam_decode)

    summary = run_unified_evaluation(cfg)

    assert "asr_ctc_loss" in summary
    assert "asr_greedy_wer" in summary
    assert "asr_beam_wer" not in summary
    assert "tts_mel_l1" not in summary


def test_unified_eval_tts_metric_examples_caps_expensive_metrics_only(monkeypatch, tmp_path: Path) -> None:
    cfg, _ = _build_unified_checkpoint_cfg(
        tmp_path,
        "+experiment.eval_modalities=tts",
        "+experiment.tts_metric_examples=1",
        "+experiment.tts_save_artifacts=false",
    )
    calls: dict[str, int] = {}

    def _fake_compute_finite_output_rate(trimmed_mels):
        calls["usability_examples"] = len(trimmed_mels)
        return 1.0

    def _fake_summarize_generated_tts_outputs(*, predicted_mels, reference_mels, references, **kwargs):
        calls["expensive_examples"] = len(predicted_mels)
        return {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.0,
            "tts_asr_cer": 0.0,
            "tts_mel_ssim": 1.0,
            "tts_waveform_pesq": 4.5,
            "tts_stoi": 1.0,
            "tts_estoi": 1.0,
            "tts_mcd": 0.0,
        }

    monkeypatch.setattr("src.tasks.unified_task.compute_finite_output_rate", _fake_compute_finite_output_rate)
    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", lambda **kwargs: 0)
    monkeypatch.setattr("src.tasks.unified_task.summarize_generated_tts_outputs", _fake_summarize_generated_tts_outputs)

    summary = run_unified_evaluation(cfg)

    assert summary["tts_finite_output_rate"] == 1.0
    assert calls["usability_examples"] == 2
    assert calls["expensive_examples"] == 1


def test_unified_eval_can_skip_tts_artifact_writes(monkeypatch, tmp_path: Path) -> None:
    cfg, artifact_root = _build_unified_checkpoint_cfg(
        tmp_path,
        "+experiment.eval_modalities=tts",
        "+experiment.tts_save_artifacts=false",
    )

    def _unexpected_save_tts_artifacts(**kwargs):
        raise AssertionError("TTS artifacts should be skipped when tts_save_artifacts=false")

    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", _unexpected_save_tts_artifacts)
    monkeypatch.setattr(
        "src.tasks.unified_task.summarize_generated_tts_outputs",
        lambda **kwargs: {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.0,
            "tts_asr_cer": 0.0,
            "tts_mel_ssim": 1.0,
            "tts_waveform_pesq": 4.5,
            "tts_stoi": 1.0,
            "tts_estoi": 1.0,
            "tts_mcd": 0.0,
        },
    )

    summary = run_unified_evaluation(cfg)

    assert summary["tts_artifact_count"] == 0.0
    assert not artifact_root.exists()


def test_unified_eval_propagates_tts_eval_profile_to_summary_calls(monkeypatch, tmp_path: Path) -> None:
    cfg, _ = _build_unified_checkpoint_cfg(
        tmp_path,
        "+experiment.eval_modalities=tts",
        "+experiment.tts_eval_profile=fast",
        "+experiment.tts_save_artifacts=false",
    )
    summarize_calls: list[dict[str, object]] = []

    def _fake_summarize_generated_tts_outputs(**kwargs):
        summarize_calls.append(kwargs)
        return {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.0,
            "tts_asr_cer": 0.0,
            "tts_mel_ssim": 1.0,
            "tts_eval_profile": str(kwargs["eval_profile"]),
        }

    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", lambda **kwargs: 0)
    monkeypatch.setattr("src.tasks.unified_task.summarize_generated_tts_outputs", _fake_summarize_generated_tts_outputs)

    summary = run_unified_evaluation(cfg)

    assert len(summarize_calls) == 2
    assert all(call["eval_profile"] == "fast" for call in summarize_calls)
    assert summary["teacher_forced_tts_eval_profile"] == "fast"
    assert summary["free_running_tts_eval_profile"] == "fast"
    assert summary["tts_eval_profile"] == "fast"


def test_unified_eval_uses_native_seq2seq_asr_route_when_model_exposes_generate_asr(monkeypatch, tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "u1_eval.pt"
    cfg = compose_config(
        "task=unified_speecht5_u1_factorized",
        "data=unified_phasea_clean100_holdout_a1_aligned",
        "model=unified_speecht5_u1_factorized",
        "experiment=phasea_unified_speecht5_u1_factorized_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.asr.batch_size=1",
        "data.asr.num_workers=0",
        "data.tts.batch_size=1",
        "data.tts.num_workers=0",
        "experiment.eval_modalities=asr",
        f"experiment.checkpoint_path={checkpoint_path}",
    )

    class FakeUnifiedSeq2SeqModel(nn.Module):
        uses_generate_asr = True

        def forward_asr(self, batch: ASRBatch) -> dict[str, torch.Tensor]:
            assert batch.texts == ["shared content"]
            return {"loss": torch.tensor(0.25)}

        def generate_asr(self, batch: ASRBatch, *, num_beams: int, max_length: int | None = None):
            del batch, max_length
            hypothesis = "shared content" if num_beams == 1 else "shared beam content"
            return {"hypotheses": [hypothesis]}

    task = UnifiedTask(cfg)

    def _fake_asr_eval_loader():
        batch = ASRBatch(
            audio=torch.zeros(1, 32),
            audio_lens=torch.tensor([32], dtype=torch.long),
            text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
            text_lens=torch.tensor([3], dtype=torch.long),
            texts=["shared content"],
        )
        metadata = ASRBatchMetadata(
            speaker_id=torch.tensor([0], dtype=torch.long),
            utterance_id=["utt_0"],
        )
        return [ASRCollatorOutput(batch=batch, metadata=metadata)]

    task.build_asr_eval_dataloader = _fake_asr_eval_loader  # type: ignore[method-assign]
    fake_model = FakeUnifiedSeq2SeqModel()

    monkeypatch.setattr(
        "src.tasks.unified_task.load_unified_checkpoint",
        lambda cfg, device=None: (task, fake_model.to(device or torch.device("cpu")), {"completed_steps": 2}),
    )
    monkeypatch.setattr("src.tasks.unified_task.save_decode_samples", lambda **kwargs: 1)

    summary = run_unified_evaluation(cfg)

    assert summary["checkpoint_path"] == str(checkpoint_path)
    assert summary["checkpoint_step"] == 2.0
    assert summary["asr_backend"] == "speecht5_seq2seq"
    assert summary["asr_seq2seq_loss"] == 0.25
    assert summary["asr_decode_sample_count"] == 1.0
    assert summary["asr_wer"] == 0.0


def test_unified_eval_emits_anchor_comparable_tts_fields_and_keeps_legacy_free_running_keys(
    monkeypatch,
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "u1_tts_eval.pt"
    cfg = compose_config(
        "task=unified_speecht5_u1_factorized",
        "data=unified_phasea_clean100_holdout_a1_aligned",
        "model=unified_speecht5_u1_factorized",
        "experiment=phasea_unified_speecht5_u1_factorized_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.asr.batch_size=1",
        "data.asr.num_workers=0",
        "data.tts.batch_size=1",
        "data.tts.num_workers=0",
        "experiment.eval_modalities=tts",
        f"experiment.checkpoint_path={checkpoint_path}",
    )
    summarize_calls: list[dict[str, object]] = []

    class FakeUnifiedTTSModel(nn.Module):
        def forward_tts(self, batch: TTSBatch) -> dict[str, torch.Tensor]:
            return {"mel": batch.mel.clone()}

        def generate_tts(self, batch: TTSBatch) -> dict[str, torch.Tensor]:
            return {
                "mel": batch.mel.clone(),
                "predicted_mel_lens": batch.mel_lens.clone(),
            }

    def _fake_summarize_generated_tts_outputs(**kwargs):
        summarize_calls.append(kwargs)
        if len(summarize_calls) == 1:
            return {
                "tts_asr_backend": "debug_constant_blank_asr",
                "tts_asr_wer": 0.11,
                "tts_asr_cer": 0.22,
                "tts_mel_ssim": 0.33,
            }
        return {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.44,
            "tts_asr_cer": 0.55,
            "tts_mel_ssim": 0.66,
        }

    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", lambda **kwargs: 0)
    monkeypatch.setattr("src.tasks.unified_task.summarize_generated_tts_outputs", _fake_summarize_generated_tts_outputs)
    task = UnifiedTask(cfg)

    def _fake_tts_eval_loader():
        batch = TTSBatch(
            text_tokens=torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
            text_lens=torch.tensor([3, 2], dtype=torch.long),
            mel=torch.randn(2, 6, 80),
            mel_lens=torch.tensor([6, 5], dtype=torch.long),
            speaker_id=torch.tensor([0, 1], dtype=torch.long),
            texts=["anchor aligned one", "anchor aligned two"],
        )
        metadata = TTSBatchMetadata(
            speaker_id=torch.tensor([0, 1], dtype=torch.long),
            utterance_id=["tts_utt_0", "tts_utt_1"],
        )
        return [TTSCollatorOutput(batch=batch, metadata=metadata)]

    task.build_tts_eval_dataloader = _fake_tts_eval_loader  # type: ignore[method-assign]

    monkeypatch.setattr(
        "src.tasks.unified_task.load_unified_checkpoint",
        lambda cfg, device=None: (task, FakeUnifiedTTSModel().to(device or torch.device("cpu")), {"completed_steps": 2}),
    )

    summary = run_unified_evaluation(cfg)

    assert len(summarize_calls) == 2
    assert all(call["waveform_backend_name"] == "speecht5_hifigan" for call in summarize_calls)
    assert "teacher_forced_tts_mel_l1" in summary
    assert summary["teacher_forced_tts_mel_l1"] == summary["tts_mel_l1"]
    assert summary["teacher_forced_tts_asr_wer"] == 0.11
    assert summary["teacher_forced_tts_asr_cer"] == 0.22
    assert summary["free_running_tts_asr_wer"] == 0.44
    assert summary["free_running_tts_asr_cer"] == 0.55
    assert summary["tts_asr_wer"] == 0.44
    assert summary["tts_asr_cer"] == 0.55
    assert summary["tts_generated_examples"] == 2.0


def test_unified_eval_dry_run_short_circuits_before_checkpoint_load(monkeypatch, tmp_path: Path) -> None:
    cfg, _ = _build_unified_checkpoint_cfg(tmp_path, "experiment.dry_run=true")

    def _unexpected_load_unified_checkpoint(*args, **kwargs):
        raise AssertionError("dry-run unified eval should not load checkpoint or build eval state")

    monkeypatch.setattr("src.tasks.unified_task.load_unified_checkpoint", _unexpected_load_unified_checkpoint)

    summary = run_unified_evaluation(cfg)

    assert summary["status"] == "dry_run"
    assert summary["checkpoint_path"] == str(cfg.experiment.checkpoint_path)


def test_unified_eval_uses_eval_specific_batch_sizes(tmp_path: Path) -> None:
    cfg, _ = _build_unified_checkpoint_cfg(
        tmp_path,
        "+data.asr.eval_batch_size=7",
        "+data.tts.eval_batch_size=5",
    )
    task = UnifiedTask(cfg)

    assert task.build_asr_eval_dataloader().batch_size == 7
    assert task.build_tts_eval_dataloader().batch_size == 5


def test_unified_eval_passes_progress_callback_and_writes_summary_file(monkeypatch, tmp_path: Path) -> None:
    eval_summary_path = tmp_path / "running_eval_summary.json"
    cfg, _ = _build_unified_checkpoint_cfg(
        tmp_path,
        "+experiment.eval_modalities=tts",
        f"+experiment.eval_summary_path={eval_summary_path}",
        "+experiment.eval_progress_every_n_batches=1",
        "+experiment.tts_save_artifacts=false",
    )
    observed_callbacks: list[bool] = []

    def _fake_summarize_generated_tts_outputs(*, progress_callback=None, **kwargs):
        observed_callbacks.append(progress_callback is not None)
        if progress_callback is not None:
            progress_callback("asr_intelligibility", {"event": "start"})
            progress_callback("asr_intelligibility", {"event": "done", "stage_elapsed_sec": 0.25})
        return {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.0,
            "tts_asr_cer": 0.0,
            "tts_mel_ssim": 1.0,
            "tts_waveform_pesq": 4.5,
            "tts_stoi": 1.0,
            "tts_estoi": 1.0,
            "tts_mcd": 0.0,
        }

    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", lambda **kwargs: 0)
    monkeypatch.setattr(
        "src.tasks.unified_task.summarize_generated_tts_outputs",
        _fake_summarize_generated_tts_outputs,
    )

    summary = run_unified_evaluation(cfg)

    assert observed_callbacks == [True, True]
    assert eval_summary_path.exists()
    assert summary["status"] == "completed"
