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


def _compose_factorized_train_cfg(*overrides: str):
    return compose_config(
        "task=factorized_baseline",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=factorized_baseline",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_factorized_baseline_clean100k",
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


def _compose_factorized_eval_cfg(*overrides: str):
    return compose_config(
        "task=factorized_baseline",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=factorized_baseline",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_factorized_baseline_clean100k_eval",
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


def test_factorized_train_surface_composes_and_resolves_unified_task() -> None:
    cfg = _compose_factorized_train_cfg()

    assert cfg.task.name == "factorized_baseline"
    assert cfg.model.name == "factorized_baseline"
    assert cfg.experiment.name == "phasea_factorized_baseline_clean100k"
    assert get_task_spec("factorized_baseline").runner_key == "factorized_baseline"

    runner = build_task_runner(cfg)
    assert isinstance(runner, UnifiedTask)


def test_factorized_train_dry_run_surface_exists() -> None:
    summary = run_train_entrypoint(
        _compose_factorized_train_cfg(
            "trainer.max_steps=0",
        )
    )

    assert "status: dry_run" in summary
    assert "task: factorized_baseline" in summary


def test_factorized_eval_dry_run_surface_exists(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "dummy_factorized.pt"
    torch.save({"model_state_dict": {}, "optimizer_state_dict": {}}, checkpoint_path)

    summary = run_unified_evaluation(
        _compose_factorized_eval_cfg(
            "experiment.dry_run=true",
            f"experiment.checkpoint_path={checkpoint_path}",
        )
    )

    assert summary["status"] == "dry_run"
    assert summary["checkpoint_path"].endswith("dummy_factorized.pt")


def test_factorized_matched_asr_only_control_surfaces_compose_and_dry_run(tmp_path: Path) -> None:
    train_cfg = _compose_factorized_train_cfg(
        "experiment=phasea_factorized_baseline_clean100k_asr_only",
    )
    eval_cfg = _compose_factorized_eval_cfg(
        "experiment=phasea_factorized_baseline_clean100k_asr_only_eval",
        f"experiment.checkpoint_path={tmp_path / 'factorized_asr_only.pt'}",
    )

    assert train_cfg.experiment.name == "phasea_factorized_baseline_clean100k_asr_only"
    assert train_cfg.experiment.training_modalities == "asr"
    assert train_cfg.experiment.eval_modalities == "asr"
    assert eval_cfg.experiment.name == "phasea_factorized_baseline_clean100k_asr_only_eval"
    assert eval_cfg.experiment.eval_modalities == "asr"

    train_summary = run_train_entrypoint(
        _compose_factorized_train_cfg(
            "experiment=phasea_factorized_baseline_clean100k_asr_only",
            "trainer.max_steps=0",
        )
    )
    assert "status: dry_run" in train_summary
    assert "task: factorized_baseline" in train_summary

    eval_summary = run_unified_evaluation(
        _compose_factorized_eval_cfg(
            "experiment=phasea_factorized_baseline_clean100k_asr_only_eval",
            "experiment.dry_run=true",
            f"experiment.checkpoint_path={tmp_path / 'factorized_asr_only_eval.pt'}",
        )
    )
    assert eval_summary["status"] == "dry_run"
    assert eval_summary["checkpoint_path"].endswith("factorized_asr_only_eval.pt")


def test_factorized_matched_tts_only_control_surfaces_compose_and_dry_run(tmp_path: Path) -> None:
    train_cfg = _compose_factorized_train_cfg(
        "experiment=phasea_factorized_baseline_clean100k_tts_only",
    )
    eval_cfg = _compose_factorized_eval_cfg(
        "experiment=phasea_factorized_baseline_clean100k_tts_only_eval",
        f"experiment.checkpoint_path={tmp_path / 'factorized_tts_only.pt'}",
    )

    assert train_cfg.experiment.name == "phasea_factorized_baseline_clean100k_tts_only"
    assert train_cfg.experiment.training_modalities == "tts"
    assert train_cfg.experiment.eval_modalities == "tts"
    assert eval_cfg.experiment.name == "phasea_factorized_baseline_clean100k_tts_only_eval"
    assert eval_cfg.experiment.eval_modalities == "tts"

    train_summary = run_train_entrypoint(
        _compose_factorized_train_cfg(
            "experiment=phasea_factorized_baseline_clean100k_tts_only",
            "trainer.max_steps=0",
        )
    )
    assert "status: dry_run" in train_summary
    assert "task: factorized_baseline" in train_summary

    eval_summary = run_unified_evaluation(
        _compose_factorized_eval_cfg(
            "experiment=phasea_factorized_baseline_clean100k_tts_only_eval",
            "experiment.dry_run=true",
            f"experiment.checkpoint_path={tmp_path / 'factorized_tts_only_eval.pt'}",
        )
    )
    assert eval_summary["status"] == "dry_run"
    assert eval_summary["checkpoint_path"].endswith("factorized_tts_only_eval.pt")


def test_factorized_baseline_build_exposes_split_decoder_modules() -> None:
    model = UnifiedTask(_compose_factorized_train_cfg()).build_model()

    assert getattr(model, "uses_faithful_official_base_init", False) is True
    assert hasattr(model, "shared_decoder_prefix")
    assert hasattr(model, "asr_private_decoder_suffix")
    assert hasattr(model, "tts_private_decoder_suffix")
    assert model.asr_factorized_decoder.layerdrop == 0.0
    assert model.tts_factorized_decoder.layerdrop == 0.0
    assert model.metadata.row_name == "factorized_baseline"
    assert model.metadata.sharing_regime == "factorized_baseline"
    assert model.asr_model.speecht5.decoder.wrapped_decoder is not model.tts_model.speecht5.decoder.wrapped_decoder


def test_factorized_baseline_shifts_decoder_capacity_from_shared_to_private() -> None:
    factorized_model = UnifiedTask(_compose_factorized_train_cfg()).build_model()
    full_shared_model = UnifiedTask(
        compose_config(
            "task=full_shared_baseline",
            "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
            "model=full_shared_baseline",
            "trainer=phasea_unified_speecht5_faithful_100k",
            "experiment=phasea_full_shared_baseline_clean100k",
            "runtime=single_gpu",
            "logging.mode=disabled",
        )
    ).build_model()

    assert factorized_model.metadata.shared_parameter_count < full_shared_model.metadata.shared_parameter_count
    assert factorized_model.metadata.private_parameter_count > full_shared_model.metadata.private_parameter_count
