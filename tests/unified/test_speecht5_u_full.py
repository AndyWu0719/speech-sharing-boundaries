from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from src.tasks.unified_task import UnifiedTask
from tests.unified.test_speecht5_u1_factorized import (
    _fake_asr_collated,
    _fake_tts_batch,
    _FakeSpeechT5ASRModel,
    _FakeSpeechT5Processor,
    _FakeSpeechT5TTSModel,
)


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _compose_u_full_cfg(*overrides: str):
    return compose_config(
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
    )


@pytest.fixture
def patch_fake_u_full_speecht5(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.models.unified import speecht5_u_full as u_full_module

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


def test_unified_speecht5_u_full_builds_with_shared_encoder_and_decoder_core(
    patch_fake_u_full_speecht5: None,
) -> None:
    cfg = _compose_u_full_cfg()
    model = UnifiedTask(cfg).build_model()
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert getattr(model, "uses_native_asr_loss", False) is True
    assert getattr(model, "uses_native_tts_loss", False) is True
    assert getattr(model, "uses_generate_asr", False) is True
    assert hasattr(model, "shared_wrapped_encoder")
    assert hasattr(model, "shared_wrapped_decoder")
    assert model.asr_model.speecht5.encoder.wrapped_encoder is model.shared_wrapped_encoder
    assert model.tts_model.speecht5.encoder.wrapped_encoder is model.shared_wrapped_encoder
    assert model.asr_model.speecht5.decoder.wrapped_decoder is model.shared_wrapped_decoder
    assert model.tts_model.speecht5.decoder.wrapped_decoder is model.shared_wrapped_decoder
    assert any(parameter.requires_grad for parameter in model.shared_wrapped_encoder.parameters())
    assert any(parameter.requires_grad for parameter in model.shared_wrapped_decoder.parameters())
    assert any(name.startswith("asr_model.speecht5.decoder.prenet") for name in trainable_names)
    assert any(name.startswith("tts_speaker_embedding") for name in trainable_names)
    assert any(name.startswith("tts_model.speech_decoder_postnet") for name in trainable_names)


def test_unified_speecht5_u_full_asr_only_route_keeps_a1_like_decoder_only_scope(
    patch_fake_u_full_speecht5: None,
) -> None:
    cfg = _compose_u_full_cfg("experiment.training_modalities=asr")
    model = UnifiedTask(cfg).build_model()
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert model.trainable_modules == ("asr_model.speecht5.decoder",)
    assert model.future_unfreeze_modules == ("shared_wrapped_encoder", "asr_model.speecht5.encoder.prenet")
    assert any(name.startswith("asr_model.speecht5.decoder") for name in trainable_names)
    assert not any(parameter.requires_grad for parameter in model.shared_wrapped_encoder.parameters())
    assert any(parameter.requires_grad for parameter in model.shared_wrapped_decoder.parameters())
    assert not any(name.startswith("tts_model") for name in trainable_names)
    assert not any(name.startswith("tts_speaker_embedding") for name in trainable_names)


def test_unified_speecht5_u_full_asr_only_route_train_smoke_skips_tts_loader(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u_full_speecht5: None,
) -> None:
    cfg = _compose_u_full_cfg("experiment.training_modalities=asr")
    task = UnifiedTask(cfg)

    def _unexpected_tts_loader(*args, **kwargs):
        raise AssertionError("TTS loader should not be built in asr-route training")

    monkeypatch.setattr(task, "build_asr_dataloader", lambda shuffle=True, context=None: ([_fake_asr_collated()], None))
    monkeypatch.setattr(task, "build_tts_dataloader", _unexpected_tts_loader)

    summary = task.run_train(max_steps=1)

    assert summary["completed_steps"] == 1.0
    assert summary["asr_steps"] == 1.0
    assert summary["tts_steps"] == 0.0
    assert summary["training_modalities"] == "asr"


def test_unified_speecht5_u_full_tts_only_route_train_smoke_skips_asr_loader(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u_full_speecht5: None,
) -> None:
    cfg = _compose_u_full_cfg("experiment.training_modalities=tts")
    task = UnifiedTask(cfg)

    def _unexpected_asr_loader(*args, **kwargs):
        raise AssertionError("ASR loader should not be built in tts-route training")

    monkeypatch.setattr(task, "build_asr_dataloader", _unexpected_asr_loader)
    monkeypatch.setattr(task, "build_tts_dataloader", lambda shuffle=True, context=None: ([_fake_tts_batch()], None))

    summary = task.run_train(max_steps=1)

    assert summary["completed_steps"] == 1.0
    assert summary["asr_steps"] == 0.0
    assert summary["tts_steps"] == 1.0
    assert summary["training_modalities"] == "tts"
