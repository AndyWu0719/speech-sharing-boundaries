from __future__ import annotations

import builtins
import importlib
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import open_dict
import pytest


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _compose_u_full_cfg(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="config",
            overrides=[
                "task=unified_speecht5_u_full",
                "data=unified_phasea_clean100_holdout_a1_aligned",
                "model=unified_speecht5_u_full",
                "trainer=phasea_unified",
                "experiment=phasea_unified_speecht5_u_full",
                "runtime=single_gpu",
                "logging.mode=disabled",
                "data.asr.batch_size=1",
                "data.asr.num_workers=0",
                "data.tts.batch_size=1",
                "data.tts.num_workers=0",
                *overrides,
            ],
        )


def _block_u2_import(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "src.models.unified.speecht5_u2_factorized":
            raise ModuleNotFoundError("No module named 'src.models.unified.speecht5_u2_factorized'")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)


def _clear_unified_modules() -> None:
    for module_name in (
        "src.tasks.unified_task",
        "src.models.unified",
        "src.models.unified.speecht5_u2_factorized",
    ):
        sys.modules.pop(module_name, None)


def test_importing_unified_task_and_unified_namespace_does_not_require_u2_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_unified_modules()
    _block_u2_import(monkeypatch)

    unified_task_module = importlib.import_module("src.tasks.unified_task")
    unified_models_module = importlib.import_module("src.models.unified")

    assert hasattr(unified_task_module, "UnifiedTask")
    assert hasattr(unified_models_module, "UnifiedSpeechT5UFullModel")


def test_unified_task_builds_u_full_without_loading_u2_model_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_unified_modules()
    _block_u2_import(monkeypatch)

    unified_task_module = importlib.import_module("src.tasks.unified_task")
    u_full_module = importlib.import_module("src.models.unified.speecht5_u_full")
    from tests.unified.test_speecht5_u1_factorized import (
        _FakeSpeechT5ASRModel,
        _FakeSpeechT5Processor,
        _FakeSpeechT5TTSModel,
    )

    monkeypatch.setattr(
        unified_task_module,
        "_load_u2_factorized_model_class",
        lambda: (_ for _ in ()).throw(AssertionError("U2 loader should not be called for U_full builds")),
    )
    monkeypatch.setattr(
        u_full_module,
        "_load_u_full_asr_speecht5_processor",
        lambda *args, **kwargs: _FakeSpeechT5Processor(),
    )
    monkeypatch.setattr(
        u_full_module,
        "_load_u_full_tts_speecht5_processor",
        lambda *args, **kwargs: _FakeSpeechT5Processor(),
    )
    monkeypatch.setattr(
        u_full_module,
        "_load_u_full_asr_speecht5_model",
        lambda *args, **kwargs: _FakeSpeechT5ASRModel(),
    )
    monkeypatch.setattr(
        u_full_module,
        "_load_u_full_tts_speecht5_model",
        lambda *args, **kwargs: _FakeSpeechT5TTSModel(),
    )

    cfg = _compose_u_full_cfg()
    model = unified_task_module.UnifiedTask(cfg).build_model()

    assert type(model).__name__ == "UnifiedSpeechT5UFullModel"
    assert model.asr_model.speecht5.encoder.wrapped_encoder is model.shared_wrapped_encoder
    assert model.tts_model.speecht5.decoder.wrapped_decoder is model.shared_wrapped_decoder


def test_requesting_u2_row_fails_locally_with_clear_error_when_u2_module_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_unified_modules()
    _block_u2_import(monkeypatch)

    unified_task_module = importlib.import_module("src.tasks.unified_task")
    cfg = _compose_u_full_cfg()
    with open_dict(cfg.model):
        cfg.model.name = "unified_speecht5_u2_factorized"

    with pytest.raises(ModuleNotFoundError, match="Unified SpeechT5 U2 factorized row was requested"):
        unified_task_module.UnifiedTask(cfg).build_model()
