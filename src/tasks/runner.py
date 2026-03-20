from collections.abc import Callable

from omegaconf import DictConfig

from src.tasks.asr_task import ASRTask
from src.tasks.tts_task import TTSTask
from src.tasks.unified_task import UnifiedTask


TaskRunnerFactory = Callable[[DictConfig], object]


_TASK_RUNNER_FACTORIES: dict[str, TaskRunnerFactory | None] = {
    "asr_only": ASRTask,
    "tts_only": TTSTask,
    "unified_full_share": UnifiedTask,
    "unified_shared_trunk": UnifiedTask,
    "unified_factorized": UnifiedTask,
    "unified_factorized_content_only": UnifiedTask,
    "unified_speecht5_u1_factorized": UnifiedTask,
    "unified_speecht5_u3_full_share": UnifiedTask,
    "unified_speecht5_u_full": UnifiedTask,
}


def build_task_runner(cfg: DictConfig) -> object:
    task_name = str(cfg.task.name)
    if task_name not in _TASK_RUNNER_FACTORIES:
        raise KeyError(f"Unknown task runner for task {task_name}")

    factory = _TASK_RUNNER_FACTORIES[task_name]
    return factory(cfg)


def run_task_train(cfg: DictConfig) -> dict[str, float]:
    max_steps = int(cfg.trainer.max_steps)
    if max_steps <= 0:
        return {}

    runner = build_task_runner(cfg)
    return runner.run_train(max_steps)
