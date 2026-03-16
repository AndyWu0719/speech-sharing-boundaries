import hydra
from omegaconf import DictConfig

from src.models.registry import get_model_spec
from src.tasks.registry import get_task_spec
from src.tasks.runner import run_task_train
from src.utils.runtime import build_run_summary, enforce_train_runtime_contract, render_summary
from src.utils.wandb_logging import log_run_summary_to_wandb


def run(cfg: DictConfig) -> str:
    runtime_context = enforce_train_runtime_contract(cfg)
    get_task_spec(str(cfg.task.name))
    get_model_spec(str(cfg.model.name))
    summary = dict(build_run_summary(cfg, stage="train", context=runtime_context))
    summary.update({key: str(value) for key, value in run_task_train(cfg).items()})
    log_run_summary_to_wandb(cfg, stage="train", summary=summary)
    return render_summary(summary)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(run(cfg))


if __name__ == "__main__":
    main()
