from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    description: str
    supports_checkpointless_evaluate: bool = False


MODEL_SPECS = {
    "asr_speecht5_warmstart_a1": ModelSpec(
        "asr_speecht5_warmstart_a1",
        "asr_only",
        "A1 warm-start SpeechT5 ASR anchor with official processor semantics and freeze-first fine-tuning.",
    ),
    "full_shared_asr_family_baseline": ModelSpec(
        "full_shared_asr_family_baseline",
        "asr_only",
        "Dedicated ASR family anchor that preserves the full-shared unified variant's active ASR route without instantiating the TTS branch.",
    ),
    "factorized_asr_family_baseline": ModelSpec(
        "factorized_asr_family_baseline",
        "asr_only",
        "Dedicated ASR family anchor that preserves the factorized unified variant's active ASR route without instantiating the TTS branch.",
    ),
    "tts_speecht5_external_control": ModelSpec(
        "tts_speecht5_external_control",
        "tts_only",
        "Frozen external Hugging Face SpeechT5 control baseline with continuous speaker embeddings.",
        supports_checkpointless_evaluate=True,
    ),
    "tts_speecht5_warmstart_a1": ModelSpec(
        "tts_speecht5_warmstart_a1",
        "tts_only",
        "A1 warm-start SpeechT5 TTS anchor with official processor semantics and freeze-first fine-tuning.",
        supports_checkpointless_evaluate=True,
    ),
    "full_shared_tts_family_baseline": ModelSpec(
        "full_shared_tts_family_baseline",
        "tts_only",
        "Dedicated TTS family anchor that preserves the full-shared unified variant's active TTS route without instantiating the ASR branch.",
    ),
    "factorized_tts_family_baseline": ModelSpec(
        "factorized_tts_family_baseline",
        "tts_only",
        "Dedicated TTS family anchor that preserves the factorized unified variant's active TTS route without instantiating the ASR branch.",
    ),
    "full_shared_baseline": ModelSpec(
        "full_shared_baseline",
        "unified",
        "Faithful SpeechT5-style full-share unified baseline with official-base initialization for all alignable shared and task-private modules.",
    ),
    "shared_trunk_baseline": ModelSpec(
        "shared_trunk_baseline",
        "unified",
        "Matched shared-trunk unified baseline with private encoder edge blocks, private decoder tails, and a shared middle semantic stack.",
    ),
    "private_tts_tail_control": ModelSpec(
        "private_tts_tail_control",
        "unified",
        "Control unified row that keeps the full-shared backbone while giving only TTS a factorized-sized private decoder tail.",
    ),
    "factorized_baseline": ModelSpec(
        "factorized_baseline",
        "unified",
        "Matched factorized unified baseline that preserves the active full-shared stack while changing only the decoder sharing boundary.",
    ),
}


MODEL_NAME_ALIASES = {
    "asr_speecht5_warmstart": "asr_speecht5_warmstart_a1",
    "tts_speecht5_warmstart": "tts_speecht5_warmstart_a1",
    "unified_speecht5_u3_full_share": "full_shared_baseline",
}


def resolve_canonical_model_name(model_name: str) -> str:
    return MODEL_NAME_ALIASES.get(model_name, model_name)


def model_names_are_compatible(requested_model_name: str, checkpoint_model_name: str) -> bool:
    return resolve_canonical_model_name(requested_model_name) == resolve_canonical_model_name(checkpoint_model_name)


def get_model_spec(model_name: str) -> ModelSpec:
    return MODEL_SPECS[resolve_canonical_model_name(model_name)]
