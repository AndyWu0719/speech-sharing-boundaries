from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
import torch

from src.tasks.registry import get_task_spec
from src.tasks.runner import build_task_runner
from src.tasks.unified_task import UnifiedTask, run_unified_evaluation
from src.train import run as run_train_entrypoint


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _compose_private_tts_tail_train_cfg(*overrides: str):
    return compose_config(
        "task=private_tts_tail_control",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=private_tts_tail_control",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_private_tts_tail_control_clean100k",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.asr.batch_size=1",
        "data.asr.eval_batch_size=1",
        "data.asr.num_workers=0",
        "data.tts.batch_size=1",
        "data.tts.eval_batch_size=1",
        "data.tts.num_workers=0",
        *overrides,
    )


def _compose_private_tts_tail_eval_cfg(*overrides: str):
    return compose_config(
        "task=private_tts_tail_control",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=private_tts_tail_control",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_private_tts_tail_control_clean100k_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.asr.batch_size=1",
        "data.asr.eval_batch_size=1",
        "data.asr.num_workers=0",
        "data.tts.batch_size=1",
        "data.tts.eval_batch_size=1",
        "data.tts.num_workers=0",
        *overrides,
    )


def test_private_tts_tail_control_train_surface_composes_and_resolves_unified_task() -> None:
    cfg = _compose_private_tts_tail_train_cfg()

    assert cfg.task.name == "private_tts_tail_control"
    assert cfg.model.name == "private_tts_tail_control"
    assert cfg.experiment.name == "phasea_private_tts_tail_control_clean100k"
    assert get_task_spec("private_tts_tail_control").runner_key == "private_tts_tail_control"

    runner = build_task_runner(cfg)
    assert isinstance(runner, UnifiedTask)


def test_private_tts_tail_control_train_dry_run_surface_exists() -> None:
    summary = run_train_entrypoint(
        _compose_private_tts_tail_train_cfg(
            "trainer.max_steps=0",
        )
    )

    assert "status: dry_run" in summary
    assert "task: private_tts_tail_control" in summary


def test_private_tts_tail_control_eval_dry_run_surface_exists(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "dummy_private_tts_tail_control.pt"
    torch.save({"model_state_dict": {}, "optimizer_state_dict": {}}, checkpoint_path)

    summary = run_unified_evaluation(
        _compose_private_tts_tail_eval_cfg(
            "experiment.dry_run=true",
            f"experiment.checkpoint_path={checkpoint_path}",
        )
    )

    assert summary["status"] == "dry_run"
    assert summary["checkpoint_path"].endswith("dummy_private_tts_tail_control.pt")


def test_private_tts_tail_control_build_keeps_asr_decoder_shared_and_tts_tail_private() -> None:
    model = UnifiedTask(_compose_private_tts_tail_train_cfg()).build_model()

    assert getattr(model, "uses_faithful_official_base_init", False) is True
    assert hasattr(model, "shared_wrapped_encoder")
    assert hasattr(model, "shared_wrapped_decoder")
    assert hasattr(model, "shared_decoder_prefix")
    assert hasattr(model, "tts_private_decoder_suffix")
    assert model.metadata.row_name == "private_tts_tail_control"
    assert model.metadata.sharing_regime == "private_tts_tail_control"
    assert model.asr_model.speecht5.encoder.wrapped_encoder is model.tts_model.speecht5.encoder.wrapped_encoder
    assert model.asr_model.speecht5.decoder.wrapped_decoder is model.shared_wrapped_decoder
    assert model.tts_model.speecht5.decoder.wrapped_decoder is not model.shared_wrapped_decoder
