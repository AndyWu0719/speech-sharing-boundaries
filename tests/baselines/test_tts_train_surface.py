from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from src.data.batch_types import TTSBatch
from src.tasks.tts_task import TTSTask


def _make_tts_cfg(tmp_path: Path):
    return OmegaConf.create(
        {
            "task": {"name": "tts_only"},
            "data": {
                "dataset_root": str(tmp_path),
                "split": "train-clean-100",
                "sample_rate_hz": 22050,
                "n_fft": 1024,
                "hop_length": 256,
                "win_length": 1024,
                "n_mels": 4,
                "batch_size": 1,
                "num_workers": 0,
                "reference_mode": "none",
            },
            "model": {
                "name": "tts_speecht5_repair_u2",
                "n_mels": 4,
                "d_model": 16,
                "ffn_dim": 64,
                "num_heads": 4,
                "encoder_layers": 1,
                "decoder_layers": 1,
                "num_speakers": 8,
                "speaker_embedding_dim": 8,
                "max_text_positions": 16,
                "max_speech_positions": 16,
                "reduction_factor": 2,
                "stop_threshold": 0.5,
                "length_loss_weight": 0.0,
                "stop_loss_weight": 0.0,
            },
            "trainer": {
                "learning_rate": 1.0e-3,
                "weight_decay": 0.0,
                "log_every_n_steps": 1,
                "lr_scheduler": "linear_warmup_cosine_decay",
                "warmup_steps": 2,
                "min_learning_rate": 1.0e-4,
                "data_seed": 7,
            },
            "experiment": {
                "checkpoint_path": str(tmp_path / "tts_train.pt"),
                "resume_from_checkpoint": False,
                "readout_steps": [1, 3],
            },
        }
    )


def _make_batch(fill_value: float) -> TTSBatch:
    return TTSBatch(
        text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        mel=torch.full((1, 4, 4), fill_value, dtype=torch.float32),
        mel_lens=torch.tensor([4], dtype=torch.long),
        speaker_id=torch.tensor([1], dtype=torch.long),
    )


class _DummyTTSModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        mel_lens: torch.Tensor | None,
        speaker_id: torch.Tensor,
        ref_audio: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        mel: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        assert mel is not None
        return {"mel": mel * self.scale}


class _CapturingReporter:
    last_instance = None

    def __init__(self, *args, **kwargs) -> None:
        type(self).last_instance = self
        self.start_metrics = None
        self.logged_steps: list[tuple[int, dict[str, float]]] = []

    def log_start(self, extra_metrics=None) -> None:
        self.start_metrics = dict(extra_metrics or {})

    def log_step(self, step, metrics, force=False) -> None:
        self.logged_steps.append((int(step), dict(metrics)))


def test_tts_train_rebuilds_dataloader_after_epoch_boundary(monkeypatch, tmp_path: Path) -> None:
    cfg = _make_tts_cfg(tmp_path)
    task = TTSTask(cfg)
    batches = [_make_batch(1.0), _make_batch(2.0)]
    build_calls: list[int] = []

    def _build_dataloader(*args, **kwargs):
        build_calls.append(len(build_calls))
        return list(batches)

    monkeypatch.setattr(task, "build_dataloader", _build_dataloader)
    monkeypatch.setattr(task, "build_model", lambda: _DummyTTSModel())
    monkeypatch.setattr("src.tasks.tts_task.TrainProgressReporter", _CapturingReporter)

    task.run_train(3)

    assert len(build_calls) == 2


def test_tts_train_scheduler_progresses_lr_and_saves_readout_checkpoints(monkeypatch, tmp_path: Path) -> None:
    cfg = _make_tts_cfg(tmp_path)
    task = TTSTask(cfg)

    def _build_dataloader(*args, **kwargs):
        return [_make_batch(1.0), _make_batch(2.0)]

    monkeypatch.setattr(task, "build_dataloader", _build_dataloader)
    monkeypatch.setattr(task, "build_model", lambda: _DummyTTSModel())
    monkeypatch.setattr("src.tasks.tts_task.TrainProgressReporter", _CapturingReporter)

    summary = task.run_train(4)
    reporter = _CapturingReporter.last_instance
    assert reporter is not None
    learning_rates = [float(metrics["learning_rate"]) for _, metrics in reporter.logged_steps]

    assert learning_rates[0] < learning_rates[1]
    assert learning_rates[1] == pytest.approx(1.0e-3)
    assert learning_rates[2] < learning_rates[1]
    assert learning_rates[3] == pytest.approx(1.0e-4, rel=1.0e-3)

    final_checkpoint = Path(str(summary["checkpoint_path"]))
    step1_checkpoint = final_checkpoint.with_name(f"{final_checkpoint.stem}_step1{final_checkpoint.suffix}")
    step3_checkpoint = final_checkpoint.with_name(f"{final_checkpoint.stem}_step3{final_checkpoint.suffix}")

    assert final_checkpoint.exists()
    assert step1_checkpoint.exists()
    assert step3_checkpoint.exists()
    assert torch.load(step1_checkpoint, map_location="cpu")["completed_steps"] == 1
    assert torch.load(step3_checkpoint, map_location="cpu")["completed_steps"] == 3
