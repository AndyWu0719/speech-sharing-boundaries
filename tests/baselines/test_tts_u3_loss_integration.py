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
                "name": "tts_speecht5_faithful_u3",
                "n_mels": 4,
                "hidden_size": 16,
                "encoder_layers": 1,
                "decoder_layers": 1,
                "encoder_attention_heads": 2,
                "decoder_attention_heads": 2,
                "encoder_ffn_dim": 32,
                "decoder_ffn_dim": 32,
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
                "lr_scheduler": "constant",
                "warmup_steps": 0,
            },
            "experiment": {
                "checkpoint_path": str(tmp_path / "tts_u3_loss.pt"),
                "resume_from_checkpoint": False,
                "readout_steps": [],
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


class _CapturingReporter:
    last_instance = None

    def __init__(self, *args, **kwargs) -> None:
        type(self).last_instance = self
        self.logged_steps: list[tuple[int, dict[str, float]]] = []

    def log_start(self, extra_metrics=None) -> None:
        pass

    def log_step(self, step, metrics, force=False) -> None:
        self.logged_steps.append((int(step), dict(metrics)))


class _NativeLossOptInModel(nn.Module):
    uses_native_train_loss = True

    def __init__(self, native_loss_value: float) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(1.0))
        self.native_loss_value = native_loss_value

    def forward(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        mel_lens: torch.Tensor | None,
        speaker_id: torch.Tensor,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        mel: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        assert mel is not None
        sentinel = self.anchor * 0.0 + self.native_loss_value
        return {"mel": torch.zeros_like(mel), "loss": sentinel}


class _LegacyStyleModelWithBogusLossKey(nn.Module):
    def __init__(self, bogus_loss_value: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))
        self.bogus_loss_value = bogus_loss_value

    def forward(
        self,
        *,
        text_tokens: torch.Tensor,
        text_lens: torch.Tensor,
        mel_lens: torch.Tensor | None,
        speaker_id: torch.Tensor,
        ref_audio: torch.Tensor | None = None,
        ref_audio_lens: torch.Tensor | None = None,
        ref_mel: torch.Tensor | None = None,
        ref_mel_lens: torch.Tensor | None = None,
        mel: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        assert mel is not None
        bogus = self.scale * 0.0 + self.bogus_loss_value
        return {"mel": mel * self.scale, "loss": bogus}


def test_tts_u3_native_loss_opt_in_uses_model_provided_train_loss(monkeypatch, tmp_path: Path) -> None:
    cfg = _make_tts_cfg(tmp_path)
    task = TTSTask(cfg)

    monkeypatch.setattr(task, "build_dataloader", lambda epoch=0: [_make_batch(3.0)])
    monkeypatch.setattr(task, "build_model", lambda: _NativeLossOptInModel(native_loss_value=7.0))
    monkeypatch.setattr("src.tasks.tts_task.TrainProgressReporter", _CapturingReporter)

    summary = task.run_train(1)
    reporter = _CapturingReporter.last_instance

    assert summary["train_loss_source"] == "native_model_loss"
    assert float(summary["last_native_model_loss"]) == pytest.approx(7.0)
    assert float(summary["last_loss"]) == pytest.approx(7.0)
    assert reporter is not None
    assert reporter.logged_steps[0][1]["native_model_loss"] == pytest.approx(7.0)


def test_tts_train_ignores_loss_key_without_native_loss_opt_in(monkeypatch, tmp_path: Path) -> None:
    cfg = _make_tts_cfg(tmp_path)
    task = TTSTask(cfg)

    monkeypatch.setattr(task, "build_dataloader", lambda epoch=0: [_make_batch(3.0)])
    monkeypatch.setattr(task, "build_model", lambda: _LegacyStyleModelWithBogusLossKey(bogus_loss_value=7.0))
    monkeypatch.setattr("src.tasks.tts_task.TrainProgressReporter", _CapturingReporter)

    summary = task.run_train(1)
    reporter = _CapturingReporter.last_instance

    assert summary["train_loss_source"] == "repo_local_loss"
    assert float(summary["last_native_model_loss"]) == 0.0
    assert float(summary["last_loss"]) == pytest.approx(3.0)
    assert reporter is not None
    assert reporter.logged_steps[0][1]["native_model_loss"] == 0.0
