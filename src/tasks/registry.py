from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    name: str
    stage: str
    description: str
    runner_key: str


TASK_SPECS = {
    "asr_only": TaskSpec("asr_only", "train", "SpeechT5 ASR single-task anchor.", "asr_only"),
    "tts_only": TaskSpec("tts_only", "train", "SpeechT5 TTS single-task baseline/control surface.", "tts_only"),
    "full_shared_baseline": TaskSpec(
        "full_shared_baseline",
        "train",
        "Faithful SpeechT5-style full-share unified row with official-base-initialized shared backbone and alignable route modules.",
        "full_shared_baseline",
    ),
    "shared_trunk_baseline": TaskSpec(
        "shared_trunk_baseline",
        "train",
        "Matched shared-trunk unified row with private encoder edge blocks and private decoder tails around a shared semantic trunk.",
        "shared_trunk_baseline",
    ),
    "private_tts_tail_control": TaskSpec(
        "private_tts_tail_control",
        "train",
        "Control unified row that keeps the full-shared backbone while giving only TTS a factorized-sized private decoder tail.",
        "private_tts_tail_control",
    ),
    "factorized_baseline": TaskSpec(
        "factorized_baseline",
        "train",
        "Matched factorized unified row that preserves the active full-shared stack while changing only the decoder sharing boundary.",
        "factorized_baseline",
    ),
}


TASK_NAME_ALIASES = {
    "unified_speecht5_u3_full_share": "full_shared_baseline",
}


def resolve_canonical_task_name(task_name: str) -> str:
    return TASK_NAME_ALIASES.get(task_name, task_name)


def task_names_are_compatible(requested_task_name: str, checkpoint_task_name: str) -> bool:
    return resolve_canonical_task_name(requested_task_name) == resolve_canonical_task_name(checkpoint_task_name)


def get_task_spec(task_name: str) -> TaskSpec:
    return TASK_SPECS[resolve_canonical_task_name(task_name)]
