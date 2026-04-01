import json
from pathlib import Path
import traceback

import hydra
from omegaconf import DictConfig

from src.models.registry import get_model_spec
from src.tasks.asr_task import resolve_asr_checkpoint_path, run_asr_evaluation
from src.tasks.tts_task import run_tts_evaluation, tts_evaluation_is_runnable
from src.tasks.registry import get_task_spec
from src.tasks.unified_task import resolve_unified_checkpoint_path, run_unified_evaluation
from src.utils.runtime import build_run_summary, render_summary
from src.utils.wandb_logging import log_run_summary_to_wandb_best_effort as log_run_summary_to_wandb


def _persist_failed_eval_summary(cfg: DictConfig, error: Exception) -> None:
    summary_path = cfg.experiment.get("eval_summary_path")
    if summary_path in (None, "", "null"):
        return
    resolved_path = Path(str(summary_path))
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {}
    if resolved_path.exists():
        try:
            existing = json.loads(resolved_path.read_text())
        except Exception:
            existing = {}
        if isinstance(existing, dict):
            payload.update(existing)

    payload.update(
        {
            "status": "failed",
            "task": str(cfg.task.name),
            "task_family": str(cfg.task.family),
            "model": str(cfg.model.name),
            "experiment": str(cfg.experiment.name),
            "checkpoint_path": str(cfg.experiment.get("checkpoint_path", "null")),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
        }
    )
    resolved_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def run(cfg: DictConfig) -> str:
    get_task_spec(str(cfg.task.name))
    get_model_spec(str(cfg.model.name))
    summary = dict(build_run_summary(cfg, stage="evaluate"))
    if str(cfg.task.name) == "asr_only" and resolve_asr_checkpoint_path(cfg) is not None:
        summary.update({key: str(value) for key, value in run_asr_evaluation(cfg).items()})
    if str(cfg.task.name) == "tts_only" and tts_evaluation_is_runnable(cfg):
        summary.update({key: str(value) for key, value in run_tts_evaluation(cfg).items()})
    checkpoint_path = resolve_unified_checkpoint_path(cfg)
    if str(cfg.task.family) == "unified" and checkpoint_path is not None:
        summary.update({key: str(value) for key, value in run_unified_evaluation(cfg).items()})
    log_run_summary_to_wandb(cfg, stage="evaluate", summary=summary)
    return render_summary(summary)


def safe_run(cfg: DictConfig) -> str:
    try:
        return run(cfg)
    except Exception as error:
        _persist_failed_eval_summary(cfg, error)
        raise


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(safe_run(cfg))


if __name__ == "__main__":
    main()
