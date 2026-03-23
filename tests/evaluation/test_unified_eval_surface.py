from pathlib import Path

import torch

from src.data.collators import TTSBatchMetadata, TTSCollatorOutput
from src.tasks.unified_task import UnifiedTask, run_unified_evaluation
from tests.unified.test_full_shared_baseline import (
    _compose_u3_eval_cfg,
    _fake_asr_collated,
    _fake_tts_batch,
    patch_fake_u3_speecht5,
)


def _build_checkpoint_backed_u3_eval_cfg(
    tmp_path: Path,
    monkeypatch,
    patch_fake_u3_speecht5: None,
    *overrides: str,
):
    checkpoint_path = tmp_path / "u3_eval.pt"
    artifact_root = tmp_path / "artifacts"
    cfg = _compose_u3_eval_cfg(
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
        "experiment.eval_batches=1",
        *overrides,
    )
    task = UnifiedTask(cfg)
    model = task.build_model()
    torch.save(
        {
            "task_name": str(cfg.task.name),
            "model_name": str(cfg.model.name),
            "completed_steps": 7,
            "last_loss": 0.5,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
        },
        checkpoint_path,
    )
    return cfg, artifact_root


def _fake_tts_collated() -> TTSCollatorOutput:
    batch = _fake_tts_batch()
    batch.ref_audio = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    batch.ref_audio_lens = torch.tensor([4], dtype=torch.long)
    metadata = TTSBatchMetadata(
        speaker_id=torch.tensor([2], dtype=torch.long),
        utterance_id=["tts_utt"],
    )
    return TTSCollatorOutput(batch=batch, metadata=metadata)


def test_unified_eval_dry_run_returns_checkpoint_path(
    tmp_path: Path,
    monkeypatch,
    patch_fake_u3_speecht5: None,
) -> None:
    cfg, _ = _build_checkpoint_backed_u3_eval_cfg(
        tmp_path,
        monkeypatch,
        patch_fake_u3_speecht5,
        "experiment.dry_run=true",
    )

    summary = run_unified_evaluation(cfg)

    assert summary["status"] == "dry_run"
    assert summary["checkpoint_path"].endswith("u3_eval.pt")


def test_unified_eval_tts_only_reports_dataset_metadata_and_skips_asr(
    tmp_path: Path,
    monkeypatch,
    patch_fake_u3_speecht5: None,
) -> None:
    cfg, _ = _build_checkpoint_backed_u3_eval_cfg(
        tmp_path,
        monkeypatch,
        patch_fake_u3_speecht5,
        "experiment.eval_modalities=tts",
        "experiment.tts_save_artifacts=false",
        "experiment.tts_metric_examples=1",
        "model.speaker_embedding_backend=debug_constant",
    )

    monkeypatch.setattr(
        UnifiedTask,
        "build_asr_eval_dataloader",
        lambda self: (_ for _ in ()).throw(AssertionError("ASR dataloader should be skipped in TTS-only eval")),
    )
    monkeypatch.setattr(UnifiedTask, "build_tts_eval_dataloader", lambda self: [_fake_tts_collated()])
    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", lambda **kwargs: 0)
    monkeypatch.setattr(
        "src.tasks.unified_task.summarize_generated_tts_outputs",
        lambda **kwargs: {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.0,
            "tts_asr_cer": 0.0,
            "tts_mel_ssim": 1.0,
        },
    )

    summary = run_unified_evaluation(cfg)

    assert summary["status"] == "completed"
    assert summary["tts_eval_dataset_name"] == "libritts_trainclean_devclean_u3_full_alignment"
    assert summary["tts_eval_split"] == "dev-clean"
    assert summary["tts_secondary_eval_split"] == "eval-heldout"
    assert summary["tts_reference_mode"] == "same_speaker_audio"
    assert summary["tts_reference_splits"] == "dev-clean"
    assert "tts_mel_l1" in summary
    assert "asr_wer" not in summary


def test_unified_eval_asr_only_can_skip_beam_metrics(
    tmp_path: Path,
    monkeypatch,
    patch_fake_u3_speecht5: None,
) -> None:
    cfg, _ = _build_checkpoint_backed_u3_eval_cfg(
        tmp_path,
        monkeypatch,
        patch_fake_u3_speecht5,
        "experiment.eval_modalities=asr",
        "experiment.compute_asr_beam_metrics=false",
    )

    monkeypatch.setattr(UnifiedTask, "build_asr_eval_dataloader", lambda self: [_fake_asr_collated()])
    monkeypatch.setattr(
        UnifiedTask,
        "build_tts_eval_dataloader",
        lambda self: (_ for _ in ()).throw(AssertionError("TTS dataloader should be skipped in ASR-only eval")),
    )

    summary = run_unified_evaluation(cfg)

    assert summary["status"] == "completed"
    assert summary["asr_backend"] == "speecht5_seq2seq"
    assert "asr_wer" in summary
    assert "asr_beam_wer" not in summary
    assert "tts_mel_l1" not in summary


def test_unified_eval_caps_expensive_tts_metrics_to_metric_examples(
    tmp_path: Path,
    monkeypatch,
    patch_fake_u3_speecht5: None,
) -> None:
    cfg, _ = _build_checkpoint_backed_u3_eval_cfg(
        tmp_path,
        monkeypatch,
        patch_fake_u3_speecht5,
        "experiment.eval_modalities=tts",
        "experiment.tts_metric_examples=1",
        "experiment.tts_save_artifacts=false",
        "model.speaker_embedding_backend=debug_constant",
    )
    collated = TTSCollatorOutput(
        batch=type(_fake_tts_batch())(
        text_tokens=torch.tensor([[1, 2, 3], [1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3, 3], dtype=torch.long),
        mel=torch.randn(2, 6, 80),
        mel_lens=torch.tensor([6, 6], dtype=torch.long),
        speaker_id=torch.tensor([2, 3], dtype=torch.long),
        texts=["tts one", "tts two"],
        ref_audio=torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.5, 2.5, 3.5, 4.5]], dtype=torch.float32),
        ref_audio_lens=torch.tensor([4, 4], dtype=torch.long),
        speaker_embedding=None,
        ref_mel=None,
        ref_mel_lens=None,
        ),
        metadata=TTSBatchMetadata(
            speaker_id=torch.tensor([2, 3], dtype=torch.long),
            utterance_id=["tts_utt_1", "tts_utt_2"],
        ),
    )
    calls: dict[str, int] = {}

    monkeypatch.setattr(UnifiedTask, "build_tts_eval_dataloader", lambda self: [collated])
    monkeypatch.setattr(
        UnifiedTask,
        "build_asr_eval_dataloader",
        lambda self: (_ for _ in ()).throw(AssertionError("ASR dataloader should be skipped in TTS-only eval")),
    )
    monkeypatch.setattr("src.tasks.unified_task.save_tts_artifacts", lambda **kwargs: 0)

    def _fake_summary(**kwargs):
        calls["expensive_examples"] = len(kwargs["predicted_mels"])
        return {
            "tts_asr_backend": "debug_constant_blank_asr",
            "tts_asr_wer": 0.0,
            "tts_asr_cer": 0.0,
            "tts_mel_ssim": 1.0,
        }

    monkeypatch.setattr("src.tasks.unified_task.summarize_generated_tts_outputs", _fake_summary)

    summary = run_unified_evaluation(cfg)

    assert summary["status"] == "completed"
    assert summary["tts_generated_examples"] == 2.0
    assert calls["expensive_examples"] == 1


def test_unified_eval_tts_dataloader_uses_eval_dataset_root(
    tmp_path: Path,
    monkeypatch,
    patch_fake_u3_speecht5: None,
) -> None:
    cfg, _ = _build_checkpoint_backed_u3_eval_cfg(
        tmp_path,
        monkeypatch,
        patch_fake_u3_speecht5,
        "data.tts.dataset_root=/tmp/train-root",
        "data.tts.eval_dataset_root=/tmp/eval-root",
        "data.tts.eval_split=dev-clean",
    )
    task = UnifiedTask(cfg)
    captured: dict[str, object] = {}

    def _fake_build_tts_dataset(self, split_override=None, dataset_root_override=None):
        captured["split_override"] = split_override
        captured["dataset_root_override"] = dataset_root_override
        return []

    monkeypatch.setattr(UnifiedTask, "build_tts_dataset", _fake_build_tts_dataset)

    task.build_tts_eval_dataloader()

    assert captured["split_override"] == "dev-clean"
    assert captured["dataset_root_override"] == "/tmp/eval-root"
