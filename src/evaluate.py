import hydra
from omegaconf import DictConfig

from src.models.registry import get_model_spec
from src.tasks.asr_task import resolve_asr_checkpoint_path, run_asr_evaluation
from src.tasks.tts_task import resolve_tts_checkpoint_path, run_tts_evaluation
from src.tasks.registry import get_task_spec
from src.tasks.unified_task import resolve_unified_checkpoint_path, run_unified_evaluation
from src.utils.runtime import build_run_summary, render_summary
from src.utils.wandb_logging import log_run_summary_to_wandb_best_effort as log_run_summary_to_wandb


def run(cfg: DictConfig) -> str:
    get_task_spec(str(cfg.task.name))
    get_model_spec(str(cfg.model.name))
    summary = dict(build_run_summary(cfg, stage="evaluate"))
    if str(cfg.task.name) == "asr_only" and resolve_asr_checkpoint_path(cfg) is not None:
        summary.update({key: str(value) for key, value in run_asr_evaluation(cfg).items()})
    if str(cfg.task.name) == "tts_only" and resolve_tts_checkpoint_path(cfg) is not None:
        summary.update({key: str(value) for key, value in run_tts_evaluation(cfg).items()})
    checkpoint_path = resolve_unified_checkpoint_path(cfg)
    if str(cfg.task.family) == "unified" and checkpoint_path is not None:
        summary.update({key: str(value) for key, value in run_unified_evaluation(cfg).items()})
    log_run_summary_to_wandb(cfg, stage="evaluate", summary=summary)
    return render_summary(summary)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(run(cfg))


if __name__ == "__main__":
    main()
