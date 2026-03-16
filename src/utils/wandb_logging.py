import os
import warnings
from collections.abc import Mapping
from typing import Any

from omegaconf import DictConfig, OmegaConf


def _load_wandb():
    import wandb

    return wandb


def _resolve_wandb_mode(cfg: DictConfig) -> str:
    configured_mode = str(cfg.logging.mode)
    if configured_mode == "disabled":
        return "disabled"
    if (
        configured_mode == "online"
        and bool(cfg.logging.get("offline_fallback", False))
        and not os.environ.get("WANDB_API_KEY")
    ):
        return "offline"
    return configured_mode


def _coerce_summary_value(value: object) -> object:
    if not isinstance(value, str):
        return value
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _metrics_payload(summary: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in summary.items()
        if isinstance(value, (int, float, bool))
    }


def _init_run(wandb_module: Any, cfg: DictConfig, stage: str, mode: str):
    config_summary = OmegaConf.to_container(cfg, resolve=True)
    run_name = f"{cfg.task.name}-{stage}-seed{cfg.seed}"
    return wandb_module.init(
        project=str(cfg.project.name),
        name=run_name,
        group=str(cfg.experiment.name),
        tags=[stage, str(cfg.task.name), str(cfg.task.family), str(cfg.model.name)],
        config=config_summary,
        mode=mode,
        reinit=True,
    )


def _write_summary_to_run(run: Any, summary: Mapping[str, object]) -> None:
    normalized_summary = {key: _coerce_summary_value(value) for key, value in summary.items()}
    metrics_payload = _metrics_payload(normalized_summary)
    if metrics_payload:
        run.log(metrics_payload)
    run.summary.update(normalized_summary)
    run.finish()


def _log_run_summary_to_wandb_mode(cfg: DictConfig, stage: str, summary: Mapping[str, object], mode: str) -> None:
    if str(cfg.logging.provider) != "wandb":
        return

    if mode == "disabled":
        return

    wandb_module = _load_wandb()
    run = _init_run(wandb_module, cfg, stage=stage, mode=mode)
    _write_summary_to_run(run, summary)


def log_run_summary_to_wandb(cfg: DictConfig, stage: str, summary: Mapping[str, object]) -> None:
    mode = _resolve_wandb_mode(cfg)
    try:
        _log_run_summary_to_wandb_mode(cfg, stage=stage, summary=summary, mode=mode)
    except Exception:
        if mode != "online" or not bool(cfg.logging.get("offline_fallback", False)):
            raise
        _log_run_summary_to_wandb_mode(cfg, stage=stage, summary=summary, mode="offline")


def log_run_summary_to_wandb_best_effort(cfg: DictConfig, stage: str, summary: Mapping[str, object]) -> str:
    mode = _resolve_wandb_mode(cfg)
    if str(cfg.logging.provider) != "wandb":
        return "skipped"
    if mode == "disabled":
        return "disabled"

    try:
        _log_run_summary_to_wandb_mode(cfg, stage=stage, summary=summary, mode=mode)
        return mode
    except Exception as error:
        if mode == "online" and bool(cfg.logging.get("offline_fallback", False)):
            try:
                _log_run_summary_to_wandb_mode(cfg, stage=stage, summary=summary, mode="offline")
            except Exception as offline_error:
                warnings.warn(
                    (
                        f"W&B logging failed for {stage} after local outputs were ready: {error}. "
                        f"Offline fallback also failed: {offline_error}"
                    ),
                    RuntimeWarning,
                    stacklevel=2,
                )
                return "failed"
            warnings.warn(
                f"W&B online logging failed for {stage}; falling back to offline logging: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            return "offline_fallback"
        warnings.warn(
            f"W&B logging failed for {stage} after local outputs were ready: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return "failed"
