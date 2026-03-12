import os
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


def log_run_summary_to_wandb(cfg: DictConfig, stage: str, summary: Mapping[str, object]) -> None:
    if str(cfg.logging.provider) != "wandb":
        return

    mode = _resolve_wandb_mode(cfg)
    if mode == "disabled":
        return

    wandb_module = _load_wandb()
    try:
        run = _init_run(wandb_module, cfg, stage=stage, mode=mode)
    except Exception:
        if mode != "online" or not bool(cfg.logging.get("offline_fallback", False)):
            raise
        run = _init_run(wandb_module, cfg, stage=stage, mode="offline")

    normalized_summary = {key: _coerce_summary_value(value) for key, value in summary.items()}
    metrics_payload = _metrics_payload(normalized_summary)
    if metrics_payload:
        run.log(metrics_payload)
    run.summary.update(normalized_summary)
    run.finish()
