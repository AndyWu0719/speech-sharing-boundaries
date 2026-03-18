from src.models.baselines.tts_speecht5_warmstart_a1 import (
    TTSSpeechT5WarmstartA1Model,
    _load_a1_tts_speecht5_model,
    _load_a1_tts_speecht5_processor,
)


TTSSpeechT5WarmstartU4aModel = TTSSpeechT5WarmstartA1Model
_load_u4_speecht5_processor = _load_a1_tts_speecht5_processor
_load_u4_speecht5_model = _load_a1_tts_speecht5_model
