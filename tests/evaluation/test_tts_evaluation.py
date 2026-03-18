import json
from pathlib import Path

import pytest
import torch
import torchaudio
from hydra import compose, initialize_config_dir
from torch import nn

from src import evaluate
from src.tasks.tts_task import TTSTask, load_tts_checkpoint, run_tts_evaluation


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _build_tiny_libritts(root: Path) -> Path:
    sample_rate_hz = 24_000
    utterances = [
        ("41", "12", "41_12_000001", "shared content"),
        ("42", "15", "42_15_000001", "private acoustics"),
    ]
    for speaker_id, chapter_id, utterance_id, text in utterances:
        chapter_root = root / "train-clean-100" / speaker_id / chapter_id
        chapter_root.mkdir(parents=True, exist_ok=True)
        duration_steps = sample_rate_hz // 8
        waveform = torch.sin(torch.linspace(0, 12.56, steps=duration_steps)).unsqueeze(0)
        torchaudio.save(str(chapter_root / f"{utterance_id}.wav"), waveform, sample_rate_hz)
        (chapter_root / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def _build_same_speaker_reference_libritts(root: Path) -> Path:
    sample_rate_hz = 16_000
    utterances = [
        ("41", "12", "41_12_000001", "first speaker anchor", 180.0, 0.40),
        ("41", "12", "41_12_000002", "first speaker heldout", 260.0, 0.32),
        ("42", "15", "42_15_000001", "second speaker anchor", 220.0, 0.38),
        ("42", "15", "42_15_000002", "second speaker heldout", 300.0, 0.29),
    ]
    for speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in utterances:
        chapter_root = root / "train-clean-100" / speaker_id / chapter_id
        chapter_root.mkdir(parents=True, exist_ok=True)
        waveform = torch.sin(torch.linspace(0, frequency_hz, steps=int(sample_rate_hz * duration_s))).unsqueeze(0)
        torchaudio.save(str(chapter_root / f"{utterance_id}.wav"), waveform, sample_rate_hz)
        (chapter_root / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def test_run_tts_evaluation_emits_intelligibility_and_quality_metrics(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_eval.pt"
    artifact_root = tmp_path / "tts_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts",
        "model=tts_mel",
        "experiment=phasea_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=2",
        "data.num_workers=0",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
    )

    task = TTSTask(cfg)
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

    monkeypatch.setattr(
        "src.evaluation.tts_metrics.transcribe_waveforms_with_asr_backend",
        lambda waveforms, sample_rate_hz, backend_name: ["shared content", "private acoustic"],
    )

    summary = run_tts_evaluation(cfg)

    assert summary["status"] == "completed"
    assert summary["tts_asr_backend"] == "torchaudio_wav2vec2_asr_base_960h"
    assert "tts_asr_wer" in summary
    assert "tts_asr_cer" in summary
    assert "tts_mel_ssim" in summary
    assert "tts_waveform_pesq" in summary
    assert "tts_stoi" in summary
    assert "tts_estoi" in summary
    assert "tts_mcd" in summary
    assert summary["tts_artifact_count"] >= 1
    assert Path(str(summary["tts_artifact_root"])).exists()
    assert any(path.suffix == ".wav" for path in artifact_root.rglob("*"))


def test_run_tts_evaluation_prioritizes_explicit_checkpoint_over_checkpointless_a1_support(
    monkeypatch, tmp_path: Path
) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "a1_tts_step2000.pt"
    artifact_root = tmp_path / "a1_tts_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout_repair_u4a",
        "model=tts_speecht5_warmstart_a1",
        "experiment=phasea_tts_warmstart_a1_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=1",
        "data.num_workers=0",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        "data.eval_split=train-clean-100",
        "experiment.eval_batches=1",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
        "experiment.tts_artifact_examples=0",
        "experiment.tts_intelligibility_backend=debug_constant_blank_asr",
        "experiment.tts_waveform_backend=speecht5_hifigan",
    )

    class FakeWarmstartCheckpointModel(nn.Module):
        uses_native_train_loss = True
        uses_processor_texts = True

        def eval(self):
            return self

        def to(self, device):
            return self

        def forward(
            self,
            *,
            text_tokens: torch.Tensor,
            text_lens: torch.Tensor,
            mel_lens: torch.Tensor | None,
            speaker_id: torch.Tensor,
            texts: list[str] | None = None,
            ref_audio: torch.Tensor | None = None,
            ref_audio_lens: torch.Tensor | None = None,
            ref_mel: torch.Tensor | None = None,
            ref_mel_lens: torch.Tensor | None = None,
            mel: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            del text_tokens, text_lens, speaker_id, texts, ref_audio, ref_audio_lens, ref_mel, ref_mel_lens
            assert mel is not None
            assert mel_lens is not None
            return {
                "mel": mel.clone(),
                "loss": torch.zeros((), device=mel.device),
            }

        def generate(
            self,
            *,
            text_tokens: torch.Tensor,
            text_lens: torch.Tensor,
            speaker_id: torch.Tensor,
            texts: list[str] | None = None,
            ref_audio: torch.Tensor | None = None,
            ref_audio_lens: torch.Tensor | None = None,
            ref_mel: torch.Tensor | None = None,
            ref_mel_lens: torch.Tensor | None = None,
            max_frames: int | None = None,
        ) -> dict[str, torch.Tensor]:
            del text_tokens, text_lens, speaker_id, ref_audio, ref_audio_lens, ref_mel, ref_mel_lens
            assert texts is not None
            assert max_frames is None or max_frames > 0
            batch_size = len(texts)
            predicted_mel_lens = torch.full((batch_size,), 12, dtype=torch.long)
            return {
                "mel": torch.zeros(batch_size, 12, 80),
                "predicted_mel_lens": predicted_mel_lens,
            }

    real_task = TTSTask(cfg)
    loaded_paths: list[Path] = []

    monkeypatch.setattr(
        "src.tasks.tts_task.load_tts_checkpoint",
        lambda cfg, device=None: (
            loaded_paths.append(Path(str(cfg.experiment.checkpoint_path)))
            or (
                real_task,
                FakeWarmstartCheckpointModel(),
                {
                    "completed_steps": 2000,
                    "task_name": str(cfg.task.name),
                    "model_name": str(cfg.model.name),
                },
            )
        ),
    )
    monkeypatch.setattr(
        TTSTask,
        "build_model",
        lambda self: (_ for _ in ()).throw(
            AssertionError("checkpointless build_model path should not run when experiment.checkpoint_path is set")
        ),
    )
    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_speecht5_hifigan_vocoder",
        lambda: (lambda spectrogram: torch.ones(spectrogram.shape[0], 2560)),
        raising=False,
    )
    monkeypatch.setattr(
        "src.tasks.tts_task.summarize_generated_tts_outputs",
        lambda *args, **kwargs: {"tts_asr_backend": "debug_constant_blank_asr", "tts_asr_wer": 1.0, "tts_asr_cer": 1.0},
    )

    summary = run_tts_evaluation(cfg)

    assert loaded_paths == [checkpoint_path]
    assert summary["status"] == "completed"
    assert summary["checkpoint_path"] == str(checkpoint_path)
    assert summary["checkpoint_step"] == 2000.0


@pytest.mark.parametrize(
    ("cfg_model_name", "cfg_experiment_name", "checkpoint_model_name"),
    [
        ("tts_speecht5_warmstart_a1", "phasea_tts_warmstart_a1_eval", "tts_speecht5_warmstart_u4a"),
        ("tts_speecht5_warmstart_u4a", "phasea_tts_warmstart_u4a_eval", "tts_speecht5_warmstart_a1"),
    ],
)
def test_load_tts_checkpoint_accepts_canonical_and_legacy_warmstart_alias_names(
    monkeypatch,
    tmp_path: Path,
    cfg_model_name: str,
    cfg_experiment_name: str,
    checkpoint_model_name: str,
) -> None:
    checkpoint_path = tmp_path / f"{cfg_model_name}_alias.pt"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        f"model={cfg_model_name}",
        "trainer=phasea_tts_warmstart",
        f"experiment={cfg_experiment_name}",
        f"experiment.checkpoint_path={checkpoint_path}",
    )

    class FakeWarmstartModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 2)

    reference_model = FakeWarmstartModel()
    torch.save(
        {
            "task_name": str(cfg.task.name),
            "model_name": checkpoint_model_name,
            "completed_steps": 2000,
            "last_loss": 0.25,
            "model_state_dict": reference_model.state_dict(),
            "optimizer_state_dict": {},
        },
        checkpoint_path,
    )
    monkeypatch.setattr(TTSTask, "build_model", lambda self: FakeWarmstartModel())

    task, model, checkpoint = load_tts_checkpoint(cfg)

    assert isinstance(task, TTSTask)
    assert isinstance(model, FakeWarmstartModel)
    assert checkpoint["model_name"] == checkpoint_model_name
    assert checkpoint["completed_steps"] == 2000


def test_run_tts_repair_evaluation_uses_hifigan_waveform_backend(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_repair_eval.pt"
    artifact_root = tmp_path / "tts_repair_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair",
        "model=tts_speecht5_repair",
        "experiment=phasea_tts_repair_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=2",
        "data.num_workers=0",
        "model.d_model=64",
        "model.ffn_dim=256",
        "model.num_heads=4",
        "model.encoder_layers=2",
        "model.decoder_layers=2",
        "model.speaker_embedding_dim=32",
        "model.num_speakers=64",
        "model.max_text_positions=128",
        "model.max_speech_positions=256",
        "data.max_mel_frames=256",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
    )

    task = TTSTask(cfg)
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

    class FakeVocoder:
        def __call__(self, mel: torch.Tensor) -> torch.Tensor:
            return torch.ones(mel.shape[0], 1, max(256, mel.shape[-1] * 8))

    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_hifigan_v3_ljspeech_vocoder",
        lambda: FakeVocoder(),
        raising=False,
    )
    monkeypatch.setattr(
        "src.evaluation.tts_metrics.transcribe_waveforms_with_asr_backend",
        lambda waveforms, sample_rate_hz, backend_name: ["shared content", "private acoustic"],
    )

    summary = run_tts_evaluation(cfg)

    assert summary["status"] == "completed"
    assert summary["tts_waveform_backend"] == "hifigan_v3_ljspeech"
    assert summary["tts_asr_backend"] == "torchaudio_wav2vec2_asr_base_960h"
    assert "tts_waveform_pesq" in summary
    assert "tts_stoi" in summary
    assert "tts_estoi" in summary
    assert "tts_mcd" in summary


def test_run_tts_repair_u2_evaluation_reports_teacher_forced_and_free_running_metrics(
    monkeypatch, tmp_path: Path
) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_repair_u2_eval.pt"
    artifact_root = tmp_path / "tts_repair_u2_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair",
        "model=tts_speecht5_repair_u2",
        "experiment=phasea_tts_repair_u2_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=2",
        "data.num_workers=0",
        "model.d_model=64",
        "model.ffn_dim=256",
        "model.num_heads=4",
        "model.encoder_layers=2",
        "model.decoder_layers=2",
        "model.speaker_embedding_dim=32",
        "model.num_speakers=64",
        "model.max_text_positions=128",
        "model.max_speech_positions=256",
        "data.max_mel_frames=256",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
        "experiment.tts_waveform_backend=griffin_lim",
    )

    task = TTSTask(cfg)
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

    transcriptions = iter(
        [
            ["shared content", "private acoustics"],
            ["", ""],
        ]
    )
    monkeypatch.setattr(
        "src.evaluation.tts_metrics.transcribe_waveforms_with_asr_backend",
        lambda waveforms, sample_rate_hz, backend_name: next(transcriptions),
    )

    summary = run_tts_evaluation(cfg)

    assert summary["status"] == "completed"
    assert "teacher_forced_tts_asr_wer" in summary
    assert "teacher_forced_tts_asr_cer" in summary
    assert "free_running_tts_asr_wer" in summary
    assert "free_running_tts_asr_cer" in summary
    assert summary["teacher_forced_tts_asr_wer"] < summary["free_running_tts_asr_wer"]
    assert summary["teacher_forced_tts_waveform_backend"] == "griffin_lim"
    assert summary["free_running_tts_waveform_backend"] == "griffin_lim"


def test_run_tts_faithful_u3_evaluation_reports_teacher_forced_and_free_running_metrics(
    monkeypatch, tmp_path: Path
) -> None:
    corpus_root = _build_same_speaker_reference_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_repair_u3_eval.pt"
    artifact_root = tmp_path / "tts_repair_u3_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u3",
        "model=tts_speecht5_faithful_u3",
        "trainer=phasea_tts_repair",
        "experiment=phasea_tts_repair_u3_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=2",
        "data.num_workers=0",
        "data.reference_splits=[train-clean-100]",
        "model.hidden_size=64",
        "model.encoder_layers=2",
        "model.decoder_layers=2",
        "model.encoder_attention_heads=4",
        "model.decoder_attention_heads=4",
        "model.encoder_ffn_dim=256",
        "model.decoder_ffn_dim=256",
        "model.speaker_embedding_dim=16",
        "model.max_text_positions=128",
        "model.max_speech_positions=256",
        "model.speaker_embedding_backend=debug_constant",
        "data.max_mel_frames=256",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        "experiment.eval_batches=1",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
    )

    task = TTSTask(cfg)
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

    class FakeVocoder:
        def __call__(self, mel: torch.Tensor) -> torch.Tensor:
            return torch.ones(mel.shape[0], max(512, mel.shape[1] * 8))

    transcriptions = iter(
        [
            ["first speaker anchor", "first speaker heldout"],
            ["", ""],
        ]
    )
    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_speecht5_hifigan_vocoder",
        lambda: FakeVocoder(),
        raising=False,
    )
    monkeypatch.setattr(
        "src.evaluation.tts_metrics.transcribe_waveforms_with_asr_backend",
        lambda waveforms, sample_rate_hz, backend_name: next(transcriptions),
    )

    summary = run_tts_evaluation(cfg)

    assert summary["status"] == "completed"
    assert "teacher_forced_tts_asr_wer" in summary
    assert "teacher_forced_tts_asr_cer" in summary
    assert "free_running_tts_asr_wer" in summary
    assert "free_running_tts_asr_cer" in summary
    assert summary["teacher_forced_tts_asr_wer"] < summary["free_running_tts_asr_wer"]
    assert summary["teacher_forced_tts_waveform_backend"] == "speecht5_hifigan"
    assert summary["free_running_tts_waveform_backend"] == "speecht5_hifigan"


def test_run_tts_evaluation_persists_running_summary_and_logs_progress(monkeypatch, tmp_path: Path, capsys) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_eval.pt"
    artifact_root = tmp_path / "tts_artifacts"
    summary_path = tmp_path / "tts_eval_summary.json"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts",
        "model=tts_mel",
        "experiment=phasea_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=1",
        "data.num_workers=0",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        "experiment.eval_batches=2",
        "+experiment.eval_progress_every_n_batches=1",
        f"+experiment.eval_summary_path={summary_path}",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
    )

    task = TTSTask(cfg)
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

    running_snapshots: list[dict[str, object]] = []

    monkeypatch.setattr("src.tasks.tts_task.save_tts_artifacts", lambda **kwargs: 0)

    def fake_summarize(**kwargs):
        progress_callback = kwargs["progress_callback"]
        progress_callback("waveform_metrics", {"emitted_by_test": "1"})
        running_snapshots.append(json.loads(summary_path.read_text()))
        return {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 1.0,
            "tts_asr_cer": 1.0,
        }

    monkeypatch.setattr("src.tasks.tts_task.summarize_generated_tts_outputs", fake_summarize)

    summary = run_tts_evaluation(cfg)
    output = capsys.readouterr().out
    persisted = json.loads(summary_path.read_text())

    assert running_snapshots
    assert running_snapshots[-1]["status"] == "running"
    assert running_snapshots[-1]["tts_eval_batches"] == 2.0
    assert running_snapshots[-1]["tts_generated_examples"] == 2.0
    assert running_snapshots[-1]["tts_eval_profile"] == "full"
    assert running_snapshots[-1]["tts_eval_substage"] == "free_running.waveform_metrics"
    assert "[tts_eval] starting" in output
    assert "[tts_eval] completed_batches=1" in output
    assert "[tts_eval] completed_batches=2" in output
    assert "[tts_eval] stage=free_running.waveform_metrics" in output
    assert "[tts_eval] finished profile=full completed_batches=2" in output
    assert summary["status"] == "completed"
    assert persisted["status"] == "completed"
    assert persisted["tts_eval_batches"] == 2.0


def test_run_tts_evaluation_fast_profile_omits_slow_waveform_metrics(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_eval.pt"
    artifact_root = tmp_path / "tts_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts",
        "model=tts_mel",
        "experiment=phasea_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=2",
        "data.num_workers=0",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        "experiment.tts_eval_profile=fast",
        "experiment.tts_intelligibility_backend=debug_constant_blank_asr",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
    )

    task = TTSTask(cfg)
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

    monkeypatch.setattr(
        "src.evaluation.tts_metrics.compute_waveform_objective_metrics",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("fast profile should skip waveform objective metrics")),
    )

    summary = run_tts_evaluation(cfg)

    assert summary["status"] == "completed"
    assert summary["tts_eval_profile"] == "fast"
    assert "tts_waveform_pesq" not in summary
    assert "tts_stoi" not in summary
    assert "tts_estoi" not in summary
    assert "tts_mcd" not in summary
    assert "teacher_forced_tts_asr_wer" in summary
    assert "free_running_tts_asr_wer" in summary
    assert "tts_mel_ssim" in summary


def test_run_tts_evaluation_full_profile_reuses_reference_waveforms_across_summary_passes(
    monkeypatch, tmp_path: Path
) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_eval.pt"
    artifact_root = tmp_path / "tts_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts",
        "model=tts_mel",
        "experiment=phasea_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=2",
        "data.num_workers=0",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        "experiment.tts_eval_profile=full",
        "experiment.tts_intelligibility_backend=debug_constant_blank_asr",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
    )

    task = TTSTask(cfg)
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

    reference_waveforms = [torch.ones(1, 64), torch.ones(1, 64)]
    prepared_reference_waveforms = [torch.ones(64), torch.ones(64)]
    render_calls: list[int] = []
    received_reference_waveforms: list[object] = []
    received_prepared_reference_waveforms: list[object] = []

    monkeypatch.setattr("src.tasks.tts_task.save_tts_artifacts", lambda **kwargs: 0)
    monkeypatch.setattr(
        "src.tasks.tts_task.render_mels_to_waveforms",
        lambda **kwargs: render_calls.append(1) or reference_waveforms,
    )
    monkeypatch.setattr(
        "src.tasks.tts_task.prepare_reference_waveforms_for_objective_metrics",
        lambda reference_waveforms, sample_rate_hz: prepared_reference_waveforms,
    )

    def fake_summarize(**kwargs):
        received_reference_waveforms.append(kwargs["reference_waveforms"])
        received_prepared_reference_waveforms.append(kwargs["prepared_reference_waveforms_for_metrics"])
        return {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 1.0,
            "tts_asr_cer": 1.0,
        }

    monkeypatch.setattr("src.tasks.tts_task.summarize_generated_tts_outputs", fake_summarize)

    summary = run_tts_evaluation(cfg)

    assert summary["status"] == "completed"
    assert render_calls == [1]
    assert received_reference_waveforms == [reference_waveforms, reference_waveforms]
    assert received_prepared_reference_waveforms == [prepared_reference_waveforms, prepared_reference_waveforms]


def test_evaluate_run_reaches_checkpoint_backed_tts_only_eval(monkeypatch, tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "tts_eval.pt"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts",
        "model=tts_mel",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "trainer.max_steps=1",
        f"experiment.checkpoint_path={checkpoint_path}",
    )
    captured: list[str] = []
    monkeypatch.setattr(
        evaluate,
        "run_tts_evaluation",
        lambda cfg: captured.append(str(cfg.model.name)) or {"status": "completed", "tts_probe_metric": 1.0},
    )
    monkeypatch.setattr(evaluate, "log_run_summary_to_wandb", lambda cfg, stage, summary: None)

    output = evaluate.run(cfg)

    assert captured == ["tts_mel"]
    assert "status: completed" in output
    assert "tts_probe_metric: 1.0" in output


def test_evaluate_run_reaches_checkpointless_external_control_tts_eval(monkeypatch, tmp_path: Path) -> None:
    artifact_root = tmp_path / "external_control_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout_repair_u3",
        "model=tts_speecht5_external_control",
        "experiment=phasea_tts_speecht5_control_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "trainer.max_steps=1",
        f"experiment.artifact_root={artifact_root}",
    )
    captured: list[str] = []
    monkeypatch.setattr(
        evaluate,
        "run_tts_evaluation",
        lambda cfg: captured.append(str(cfg.model.name)) or {"status": "completed", "tts_probe_metric": 1.0},
    )
    monkeypatch.setattr(evaluate, "log_run_summary_to_wandb", lambda cfg, stage, summary: None)

    output = evaluate.run(cfg)

    assert captured == ["tts_speecht5_external_control"]
    assert "status: completed" in output
    assert "tts_probe_metric: 1.0" in output
