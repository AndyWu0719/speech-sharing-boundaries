from dataclasses import dataclass
import os
from collections.abc import Mapping

from omegaconf import DictConfig


@dataclass(frozen=True)
class RuntimeContext:
    launcher: str
    cuda_visible_devices: str
    configured_nproc_per_node: int
    world_size: int
    local_rank: int


def build_launch_env(cfg: DictConfig) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.runtime.cuda_visible_devices)
    return env


def resolve_runtime_context(cfg: DictConfig, env: Mapping[str, str] | None = None) -> RuntimeContext:
    env_map = dict(os.environ if env is None else env)
    return RuntimeContext(
        launcher=str(cfg.runtime.launcher),
        cuda_visible_devices=str(cfg.runtime.cuda_visible_devices),
        configured_nproc_per_node=int(cfg.runtime.nproc_per_node),
        world_size=int(env_map.get("WORLD_SIZE", "1")),
        local_rank=int(env_map.get("LOCAL_RANK", "0")),
    )


def enforce_train_runtime_contract(cfg: DictConfig, env: Mapping[str, str] | None = None) -> RuntimeContext:
    env_map = dict(os.environ if env is None else env)
    context = resolve_runtime_context(cfg, env_map)
    if context.launcher == "torchrun" and context.configured_nproc_per_node > 1 and "WORLD_SIZE" not in env_map:
        raise RuntimeError("src.train requires torchrun when runtime.nproc_per_node > 1")
    if context.launcher == "torchrun" and "WORLD_SIZE" in env_map and context.world_size != context.configured_nproc_per_node:
        raise RuntimeError(
            "src.train torchrun world size does not match runtime.nproc_per_node: "
            f"{context.world_size} != {context.configured_nproc_per_node}"
        )
    return context


def build_run_summary(cfg: DictConfig, stage: str, context: RuntimeContext | None = None) -> Mapping[str, str]:
    runtime_context = resolve_runtime_context(cfg) if context is None else context
    status = "dry_run" if int(cfg.trainer.max_steps) <= 0 or bool(cfg.experiment.dry_run) else "scaffold_only"
    return {
        "stage": stage,
        "task": str(cfg.task.name),
        "status": status,
        "model_family": str(cfg.task.family),
        "cuda_visible_devices": runtime_context.cuda_visible_devices,
        "launcher": runtime_context.launcher,
        "world_size": str(runtime_context.world_size),
        "local_rank": str(runtime_context.local_rank),
        "logging_mode": str(cfg.logging.mode),
    }


def render_summary(summary: Mapping[str, str]) -> str:
    return "\n".join(f"{key}: {value}" for key, value in summary.items())
