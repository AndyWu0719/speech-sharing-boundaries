from __future__ import annotations

import json
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest
import torch

from src.models.unified.speecht5_official_base import (
    CONVERTED_OFFICIAL_BASE_DECODER_FILENAME,
    CONVERTED_OFFICIAL_BASE_ENCODER_FILENAME,
    CONVERTED_OFFICIAL_BASE_METADATA_FILENAME,
    canonical_official_speecht5_base_artifact_dir,
    convert_official_speecht5_base_checkpoint,
)
from src.models.unified.speecht5_u_full import UnifiedSpeechT5UFullModel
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


def _compose_u_full_official_cfg(*overrides: str):
    return compose_config(
        "task=unified_speecht5_u_full",
        "data=unified_phasea_clean100_holdout_a1_aligned",
        "model=unified_speecht5_u_full_official_base",
        "trainer=phasea_unified",
        "experiment=phasea_unified_speecht5_u_full_official_base",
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


def _write_fake_official_base_artifact(output_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder_state = {
        "proj.weight": torch.full((8, 1), 3.0),
        "proj.bias": torch.full((8,), -2.0),
    }
    decoder_state = {
        "weight": torch.eye(8) * 5.0,
        "bias": torch.full((8,), 1.25),
    }
    torch.save(encoder_state, output_dir / CONVERTED_OFFICIAL_BASE_ENCODER_FILENAME)
    torch.save(decoder_state, output_dir / CONVERTED_OFFICIAL_BASE_DECODER_FILENAME)
    (output_dir / CONVERTED_OFFICIAL_BASE_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "artifact_type": "speecht5_official_base_hf_aligned_shared_backbone",
                "source_repo_id": "ajyy/SpeechT5",
                "source_checkpoint_file": "speecht5_base.pt",
                "raw_model_key_count": 4,
                "converted_encoder_key_count": len(encoder_state),
                "converted_decoder_key_count": len(decoder_state),
                "ignored_raw_model_keys": [],
            }
        ),
        encoding="utf-8",
    )
    return encoder_state, decoder_state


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


def test_convert_official_speecht5_base_checkpoint_produces_hf_aligned_shared_backbone_artifact(
    tmp_path: Path,
) -> None:
    raw_checkpoint_path = tmp_path / "speecht5_base.pt"
    torch.save(
        {
            "args": None,
            "cfg": {"task": {"task": "speech_t5"}},
            "model": {
                "encoder.version": torch.tensor(1),
                "encoder.layer_norm.weight": torch.tensor([1.0, 2.0]),
                "encoder.layer_norm.bias": torch.tensor([3.0, 4.0]),
                "encoder.pos_emb.pe_k.weight": torch.tensor([[5.0, 6.0]]),
                "encoder.layers.0.self_attn.k_proj.weight": torch.tensor([[7.0]]),
                "encoder.layers.0.self_attn_layer_norm.weight": torch.tensor([8.0]),
                "encoder.layers.0.fc1.weight": torch.tensor([[9.0]]),
                "encoder.layers.0.fc2.bias": torch.tensor([10.0]),
                "encoder.layers.0.final_layer_norm.weight": torch.tensor([11.0]),
                "encoder.layers.0.norm_k.weight": torch.tensor([12.0]),
                "encoder.proj.weight": torch.tensor([[13.0]]),
                "decoder.version": torch.tensor(1),
                "decoder.layers.0.self_attn.k_proj.weight": torch.tensor([[14.0]]),
                "decoder.layers.0.fc1.weight": torch.tensor([[15.0]]),
                "decoder.layers.0.fc2.bias": torch.tensor([16.0]),
                "decoder.layers.0.final_layer_norm.weight": torch.tensor([17.0]),
                "decoder.layers.0.norm_k.weight": torch.tensor([18.0]),
                "decoder.pos_emb.pe_k.weight": torch.tensor([[19.0, 20.0]]),
            },
        },
        raw_checkpoint_path,
    )
    output_dir = tmp_path / "converted"

    metadata = convert_official_speecht5_base_checkpoint(
        raw_checkpoint_path,
        output_dir,
        repo_id="ajyy/SpeechT5",
        checkpoint_file="speecht5_base.pt",
    )
    converted_encoder = torch.load(output_dir / CONVERTED_OFFICIAL_BASE_ENCODER_FILENAME, map_location="cpu")
    converted_decoder = torch.load(output_dir / CONVERTED_OFFICIAL_BASE_DECODER_FILENAME, map_location="cpu")

    assert converted_encoder["layer_norm.weight"].tolist() == [1.0, 2.0]
    assert converted_encoder["embed_positions.pe_k.weight"].tolist() == [[5.0, 6.0]]
    assert converted_encoder["layers.0.attention.k_proj.weight"].tolist() == [[7.0]]
    assert converted_encoder["layers.0.layer_norm.weight"].tolist() == [8.0]
    assert converted_encoder["layers.0.feed_forward.intermediate_dense.weight"].tolist() == [[9.0]]
    assert converted_encoder["layers.0.feed_forward.output_dense.bias"].tolist() == [10.0]
    assert converted_encoder["layers.0.final_layer_norm.weight"].tolist() == [11.0]
    assert converted_decoder["layers.0.self_attn.k_proj.weight"].tolist() == [[14.0]]
    assert converted_decoder["layers.0.feed_forward.intermediate_dense.weight"].tolist() == [[15.0]]
    assert converted_decoder["layers.0.feed_forward.output_dense.bias"].tolist() == [16.0]
    assert converted_decoder["layers.0.final_layer_norm.weight"].tolist() == [17.0]
    assert "encoder.layers.0.norm_k.weight" in metadata["ignored_raw_model_keys"]
    assert "encoder.proj.weight" in metadata["ignored_raw_model_keys"]
    assert "decoder.pos_emb.pe_k.weight" in metadata["ignored_raw_model_keys"]


def test_unified_speecht5_u_full_builds_from_explicit_official_base_converted_artifact(
    tmp_path: Path,
    patch_fake_u_full_speecht5: None,
) -> None:
    expected_encoder_state, expected_decoder_state = _write_fake_official_base_artifact(tmp_path / "official_artifact")
    model = UnifiedSpeechT5UFullModel(
        asr_pretrained_model_name_or_path="microsoft/speecht5_asr",
        asr_processor_name_or_path="microsoft/speecht5_asr",
        tts_pretrained_model_name_or_path="microsoft/speecht5_tts",
        tts_processor_name_or_path="microsoft/speecht5_tts",
        official_base_repo_id="ajyy/SpeechT5",
        official_base_checkpoint_file="speecht5_base.pt",
        official_base_converted_dir=str(tmp_path / "official_artifact"),
        shared_backbone_init_strategy="official_base_converted",
        shared_backbone_init_source="asr",
        sample_rate_hz=16000,
        tts_num_speakers=10000,
        tts_speaker_embedding_dim=512,
        freeze_backbone=True,
        trainable_modules=(
            "shared_wrapped_encoder",
            "shared_wrapped_decoder",
            "asr_model.speecht5.decoder.prenet",
            "tts_speaker_embedding",
            "tts_speaker_embedding_projection",
            "tts_model.speech_decoder_postnet",
        ),
        future_unfreeze_modules=(
            "asr_model.speecht5.encoder.prenet",
            "tts_model.speecht5.encoder.prenet",
            "tts_model.speecht5.decoder",
            "tts_model.speech_decoder_prenet",
        ),
        local_files_only=True,
        cache_dir=None,
        asr_max_generation_length=256,
        tts_stop_threshold=0.5,
        tts_minlenratio=0.0,
        tts_maxlenratio=20.0,
        tts_max_speech_positions=2560,
    )

    assert model.shared_backbone_init_strategy == "official_base_converted"
    assert model.asr_model.speecht5.encoder.wrapped_encoder is model.shared_wrapped_encoder
    assert model.tts_model.speecht5.decoder.wrapped_decoder is model.shared_wrapped_decoder
    assert model.shared_wrapped_encoder.state_dict()["proj.weight"].tolist() == expected_encoder_state["proj.weight"].tolist()
    assert model.shared_wrapped_decoder.state_dict()["bias"].tolist() == expected_decoder_state["bias"].tolist()


def test_unified_speecht5_u_full_official_base_strategy_requires_existing_converted_artifact_dir(
    tmp_path: Path,
    patch_fake_u_full_speecht5: None,
) -> None:
    with pytest.raises(ValueError, match="official_base_converted_dir"):
        UnifiedSpeechT5UFullModel(
            asr_pretrained_model_name_or_path="microsoft/speecht5_asr",
            asr_processor_name_or_path="microsoft/speecht5_asr",
            tts_pretrained_model_name_or_path="microsoft/speecht5_tts",
            tts_processor_name_or_path="microsoft/speecht5_tts",
            official_base_repo_id="ajyy/SpeechT5",
            official_base_checkpoint_file="speecht5_base.pt",
            official_base_converted_dir=str(tmp_path / "missing_artifact"),
            shared_backbone_init_strategy="official_base_converted",
            shared_backbone_init_source="asr",
            sample_rate_hz=16000,
            tts_num_speakers=10000,
            tts_speaker_embedding_dim=512,
            freeze_backbone=True,
            trainable_modules=("shared_wrapped_encoder",),
            future_unfreeze_modules=(),
            local_files_only=True,
            cache_dir=None,
            asr_max_generation_length=256,
            tts_stop_threshold=0.5,
            tts_minlenratio=0.0,
            tts_maxlenratio=20.0,
            tts_max_speech_positions=2560,
        )


def test_unified_speecht5_u_full_official_base_leaf_uses_canonical_repo_local_artifact_path() -> None:
    cfg = _compose_u_full_official_cfg()

    assert cfg.model.shared_backbone_init_strategy == "official_base_converted"
    assert cfg.model.official_base_converted_dir == str(canonical_official_speecht5_base_artifact_dir())
    assert canonical_official_speecht5_base_artifact_dir().as_posix().endswith(
        "artifacts/speecht5_official_base/ajyy--SpeechT5__speecht5_base__hf_shared_backbone"
    )


def test_unified_speecht5_u_full_official_base_leaf_builds_from_relative_repo_local_artifact_dir(
    tmp_path: Path,
    patch_fake_u_full_speecht5: None,
) -> None:
    expected_encoder_state, expected_decoder_state = _write_fake_official_base_artifact(tmp_path / "official_artifact")
    cfg = _compose_u_full_official_cfg(f"model.official_base_converted_dir={tmp_path / 'official_artifact'}")
    model = UnifiedTask(cfg).build_model()

    assert model.shared_backbone_init_strategy == "official_base_converted"
    assert model.official_base_converted_dir == str(tmp_path / "official_artifact")
    assert model.asr_model.speecht5.encoder.wrapped_encoder is model.shared_wrapped_encoder
    assert model.tts_model.speecht5.decoder.wrapped_decoder is model.shared_wrapped_decoder
    assert model.shared_wrapped_encoder.state_dict()["proj.weight"].tolist() == expected_encoder_state["proj.weight"].tolist()
    assert model.shared_wrapped_decoder.state_dict()["bias"].tolist() == expected_decoder_state["bias"].tolist()
