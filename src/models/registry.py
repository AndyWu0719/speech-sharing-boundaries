from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    task_name: str
    family: str
    description: str


TASK_MODEL_SPECS = {
    "asr_only": ModelSpec("asr_only", "asr_only", "Speech encoder + content stack + CTC head."),
    "tts_only": ModelSpec("tts_only", "tts_only", "Text-to-mel decoder scaffold."),
    "unified_full_share": ModelSpec("unified_full_share", "unified", "Single shared latent/state."),
    "unified_shared_trunk": ModelSpec("unified_shared_trunk", "unified", "Shared middle trunk with task-specific endpoints."),
    "unified_factorized": ModelSpec("unified_factorized", "unified", "Factorized content/acoustic sharing."),
}


def get_model_spec(task_name: str) -> ModelSpec:
    return TASK_MODEL_SPECS[task_name]
