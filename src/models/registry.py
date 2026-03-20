from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    description: str
    supports_checkpointless_evaluate: bool = False


MODEL_SPECS = {
    "asr_ctc": ModelSpec("asr_ctc", "asr_only", "Speech encoder + content stack + CTC head."),
    "asr_speecht5_warmstart_a1": ModelSpec(
        "asr_speecht5_warmstart_a1",
        "asr_only",
        "A1 warm-start SpeechT5 ASR anchor with official processor semantics and freeze-first fine-tuning.",
    ),
    "tts_mel": ModelSpec("tts_mel", "tts_only", "Text-to-mel decoder scaffold."),
    "tts_speecht5_repair": ModelSpec(
        "tts_speecht5_repair",
        "tts_only",
        "U1 TTS repair baseline with SpeechT5-style transformer text-to-mel decoding.",
    ),
    "tts_speecht5_repair_u2": ModelSpec(
        "tts_speecht5_repair_u2",
        "tts_only",
        "U2 TTS repair baseline with stop-token-controlled AR decoding and reduction-factor generation.",
    ),
    "tts_speecht5_external_control": ModelSpec(
        "tts_speecht5_external_control",
        "tts_only",
        "Frozen external Hugging Face SpeechT5 control baseline with continuous speaker embeddings.",
        supports_checkpointless_evaluate=True,
    ),
    "tts_speecht5_faithful_u3": ModelSpec(
        "tts_speecht5_faithful_u3",
        "tts_only",
        "U3 small SpeechT5-faithful TTS row with guided attention and continuous speaker conditioning.",
    ),
    "tts_speecht5_warmstart_a1": ModelSpec(
        "tts_speecht5_warmstart_a1",
        "tts_only",
        "A1 warm-start SpeechT5 TTS anchor with official processor semantics and freeze-first fine-tuning.",
        supports_checkpointless_evaluate=True,
    ),
    "tts_speecht5_warmstart_u4a": ModelSpec(
        "tts_speecht5_warmstart_u4a",
        "tts_only",
        "Deprecated legacy alias for the active A1 warm-start SpeechT5 TTS anchor.",
        supports_checkpointless_evaluate=True,
    ),
    "unified_full_share": ModelSpec("unified_full_share", "unified", "Single shared latent/state."),
    "unified_full_share_300m": ModelSpec(
        "unified_full_share_300m",
        "unified",
        "Canonical 300M full-share SpeechT5-style row.",
    ),
    "unified_shared_trunk": ModelSpec("unified_shared_trunk", "unified", "Shared middle trunk with task-specific endpoints."),
    "unified_shared_trunk_300m": ModelSpec(
        "unified_shared_trunk_300m",
        "unified",
        "Canonical 300M shared-trunk SpeechT5-style row.",
    ),
    "unified_factorized": ModelSpec("unified_factorized", "unified", "Factorized content/acoustic sharing."),
    "unified_factorized_content_only_300m": ModelSpec(
        "unified_factorized_content_only_300m",
        "unified",
        "Canonical 300M structural factorization row without auxiliary disentanglement losses.",
    ),
    "unified_speecht5_u1_factorized": ModelSpec(
        "unified_speecht5_u1_factorized",
        "unified",
        "Canonical pretrained-compatible SpeechT5 U1 factorized row with anchor-aligned ASR and TTS routes.",
    ),
    "unified_speecht5_u_full": ModelSpec(
        "unified_speecht5_u_full",
        "unified",
        "SpeechT5-style full-share unified baseline with one shared central encoder-decoder backbone and task-private pre/post nets.",
    ),
    "unified_speecht5_u3_full_share": ModelSpec(
        "unified_speecht5_u3_full_share",
        "unified",
        "Faithful SpeechT5-style full-share unified baseline with official-base initialization for all alignable shared and task-private modules.",
    ),
}

MODEL_NAME_ALIASES = {
    "tts_speecht5_warmstart_u4a": "tts_speecht5_warmstart_a1",
}


def resolve_canonical_model_name(model_name: str) -> str:
    return MODEL_NAME_ALIASES.get(model_name, model_name)


def model_names_are_compatible(requested_model_name: str, checkpoint_model_name: str) -> bool:
    return resolve_canonical_model_name(requested_model_name) == resolve_canonical_model_name(checkpoint_model_name)


def get_model_spec(model_name: str) -> ModelSpec:
    return MODEL_SPECS[model_name]
