from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    name: str
    stage: str
    description: str
    runner_key: str


TASK_SPECS = {
    "asr_only": TaskSpec("asr_only", "train", "ASR-only CTC baseline.", "asr_only"),
    "tts_only": TaskSpec("tts_only", "train", "TTS-only text-to-mel baseline.", "tts_only"),
    "unified_full_share": TaskSpec("unified_full_share", "train", "Unified model with full sharing.", "unified_full_share"),
    "unified_shared_trunk": TaskSpec(
        "unified_shared_trunk",
        "train",
        "Unified model with shared trunk.",
        "unified_shared_trunk",
    ),
    "unified_factorized": TaskSpec(
        "unified_factorized",
        "train",
        "Unified model with factorized sharing.",
        "unified_factorized",
    ),
    "unified_factorized_content_only": TaskSpec(
        "unified_factorized_content_only",
        "train",
        "Canonical unified model with structural content/acoustic factorization only.",
        "unified_factorized_content_only",
    ),
    "unified_speecht5_u1_factorized": TaskSpec(
        "unified_speecht5_u1_factorized",
        "train",
        "Pretrained-compatible unified SpeechT5 factorized row with anchor-aligned ASR and TTS routes.",
        "unified_speecht5_u1_factorized",
    ),
    "unified_speecht5_u3_full_share": TaskSpec(
        "unified_speecht5_u3_full_share",
        "train",
        "Faithful SpeechT5-style full-share unified row with official-base-initialized shared backbone and alignable route modules.",
        "unified_speecht5_u3_full_share",
    ),
    "unified_speecht5_u_full": TaskSpec(
        "unified_speecht5_u_full",
        "train",
        "SpeechT5-style full-share unified baseline with one shared central encoder-decoder backbone.",
        "unified_speecht5_u_full",
    ),
}


def get_task_spec(task_name: str) -> TaskSpec:
    return TASK_SPECS[task_name]
