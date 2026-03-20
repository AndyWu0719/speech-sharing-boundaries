"""Unified model namespace reserved for later phases."""
from importlib import import_module

from src.models.unified.canonical_factorized_content_only import CanonicalFactorizedContentOnlyModel
from src.models.unified.canonical_full_share import CanonicalFullShareModel
from src.models.unified.canonical_shared_trunk import CanonicalSharedTrunkModel
from src.models.unified.factorized_share import FactorizedShareModel
from src.models.unified.full_share import FullShareModel
from src.models.unified.shared_trunk import SharedTrunkModel
from src.models.unified.speecht5_u1_factorized import UnifiedSpeechT5U1FactorizedModel
from src.models.unified.speecht5_u_full import UnifiedSpeechT5UFullModel
from src.models.unified.speecht5_u3_full_share import UnifiedSpeechT5U3FullShareModel

__all__ = [
    "FullShareModel",
    "SharedTrunkModel",
    "FactorizedShareModel",
    "CanonicalFullShareModel",
    "CanonicalSharedTrunkModel",
    "CanonicalFactorizedContentOnlyModel",
    "UnifiedSpeechT5U1FactorizedModel",
    "UnifiedSpeechT5U2FactorizedModel",
    "UnifiedSpeechT5UFullModel",
    "UnifiedSpeechT5U3FullShareModel",
]


def __getattr__(name: str):
    if name == "UnifiedSpeechT5U2FactorizedModel":
        try:
            return import_module("src.models.unified.speecht5_u2_factorized").UnifiedSpeechT5U2FactorizedModel
        except ModuleNotFoundError as exc:  # pragma: no cover - exercised via import-hygiene regression test
            raise ModuleNotFoundError(
                "Unified SpeechT5 U2 factorized row was requested, but "
                "src.models.unified.speecht5_u2_factorized is unavailable in this snapshot."
            ) from exc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
