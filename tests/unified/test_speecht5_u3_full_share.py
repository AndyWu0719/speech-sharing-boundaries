from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import pytest
import torch
from torch import nn

from src.models.unified.speecht5_official_base import (
    CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES,
    CONVERTED_OFFICIAL_BASE_METADATA_FILENAME,
    convert_official_speecht5_base_checkpoint,
)
from src.evaluate import run as run_evaluate_entrypoint
from src.tasks.registry import get_task_spec
from src.tasks.runner import build_task_runner
from src.tasks.unified_task import UnifiedTask
from src.train import run as run_train_entrypoint
from tests.unified.test_speecht5_u1_factorized import (
    _fake_asr_collated,
    _fake_tts_batch,
    _FakeSpeechT5Backbone,
    _FakeSpeechT5Processor,
    _FakeSpeechT5TTSModel,
)


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _compose_u3_cfg(*overrides: str):
    return compose_config(
        "task=unified_speecht5_u_full",
        "data=unified_phasea_clean100_holdout_a1_aligned_u3",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful",
        "experiment=phasea_unified_speecht5_u3_full_share",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.asr.batch_size=1",
        "data.asr.num_workers=0",
        "data.tts.batch_size=1",
        "data.tts.num_workers=0",
        *overrides,
    )


def _compose_u3_task_cfg(*overrides: str):
    return compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_phasea_clean100_holdout_a1_aligned_u3",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful",
        "experiment=phasea_unified_speecht5_u3_full_share",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "trainer.max_steps=0",
        "experiment.dry_run=true",
        *overrides,
    )


def _compose_u3_clean100k_task_cfg(*overrides: str):
    return compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_unified_speecht5_u3_full_share_clean100k",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "trainer.max_steps=0",
        "experiment.dry_run=true",
        *overrides,
    )


def test_unified_speecht5_u3_full_share_dedicated_task_surface_composes_and_dry_runs() -> None:
    cfg = _compose_u3_task_cfg()

    task_spec = get_task_spec(str(cfg.task.name))
    runner = build_task_runner(cfg)

    assert cfg.task.name == "unified_speecht5_u3_full_share"
    assert cfg.model.name == "unified_speecht5_u3_full_share"
    assert cfg.task.family == "unified"
    assert task_spec.runner_key == "unified_speecht5_u3_full_share"
    assert isinstance(runner, UnifiedTask)

    train_summary = run_train_entrypoint(cfg)
    evaluate_summary = run_evaluate_entrypoint(cfg)

    for summary in (train_summary, evaluate_summary):
        assert "task: unified_speecht5_u3_full_share" in summary
        assert "status: dry_run" in summary


def test_unified_speecht5_u3_full_share_clean100k_surface_composes_and_dry_runs() -> None:
    cfg = _compose_u3_clean100k_task_cfg()

    task_spec = get_task_spec(str(cfg.task.name))
    runner = build_task_runner(cfg)

    assert cfg.task.name == "unified_speecht5_u3_full_share"
    assert cfg.data.dataset_name == "unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment"
    assert cfg.model.name == "unified_speecht5_u3_full_share"
    assert cfg.experiment.name == "phasea_unified_speecht5_u3_full_share_clean100k"
    assert task_spec.runner_key == "unified_speecht5_u3_full_share"
    assert isinstance(runner, UnifiedTask)

    train_summary = run_train_entrypoint(cfg)

    assert "task: unified_speecht5_u3_full_share" in train_summary
    assert "status: dry_run" in train_summary


def test_unified_speecht5_u3_full_share_clean100k_writes_readout_and_final_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u3_speecht5: None,
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "u3_clean100k.pt"
    cfg = _compose_u3_clean100k_task_cfg(
        "experiment.training_modalities=asr",
        "experiment.dry_run=false",
        f"experiment.checkpoint_path={checkpoint_path}",
        "experiment.readout_steps=[1]",
    )
    task = UnifiedTask(cfg)

    monkeypatch.setattr(task, "build_asr_dataloader", lambda shuffle=True, context=None: ([_fake_asr_collated()], None))
    monkeypatch.setattr(task, "build_tts_dataloader", lambda shuffle=True, context=None: ([_fake_tts_batch()], None))

    summary = task.run_train(max_steps=1)

    readout_path = checkpoint_path.with_name("u3_clean100k_step1.pt")
    assert checkpoint_path.exists()
    assert readout_path.exists()
    assert summary["checkpoint_saved"] == 1.0
    assert summary["readout_checkpoint_count"] == 1.0
    assert json.loads(str(summary["readout_checkpoint_paths"])) == [str(readout_path)]


class _FakeASRTextDecoderPostnet(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)


class _FaithfulFakeSpeechT5ASRModel(nn.Module):
    def __init__(self, hidden_size: int = 8, vocab_size: int = 16) -> None:
        super().__init__()
        self.speecht5 = _FakeSpeechT5Backbone(hidden_size)
        self.text_decoder_postnet = _FakeASRTextDecoderPostnet(hidden_size, vocab_size)
        self.config = SimpleNamespace(hidden_size=hidden_size)

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
        return_dict: bool = True,
        **kwargs,
    ):
        del decoder_attention_mask, kwargs
        if not return_dict:
            raise ValueError("Fake SpeechT5 ASR model expects return_dict=True")
        if labels is None:
            raise ValueError("Fake SpeechT5 ASR model requires labels")
        encoder_output = self.speecht5.encoder(input_values=input_values, attention_mask=attention_mask)
        target_steps = labels.shape[1]
        hidden_states = self.speecht5.decoder(encoder_output.last_hidden_state[:, :target_steps, :])
        logits = self.text_decoder_postnet(hidden_states)
        loss = logits.mean()
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        num_beams: int = 1,
        max_length: int = 16,
        **kwargs,
    ) -> torch.Tensor:
        del attention_mask, kwargs
        sequence_length = max(1, min(int(max_length), 3 + int(num_beams > 1)))
        return torch.ones(input_values.shape[0], sequence_length, dtype=torch.long)


def _fill_float_state(module: nn.Module, value: float) -> None:
    with torch.no_grad():
        state_dict = module.state_dict()
        for tensor in state_dict.values():
            if tensor.dtype.is_floating_point:
                tensor.fill_(value)
            else:
                tensor.zero_()
        module.load_state_dict(state_dict, strict=True)


def _make_hybrid_initialized_fake_asr_model() -> _FaithfulFakeSpeechT5ASRModel:
    model = _FaithfulFakeSpeechT5ASRModel()
    _fill_float_state(model.speecht5.encoder.prenet, -11.0)
    _fill_float_state(model.speecht5.encoder.wrapped_encoder, -12.0)
    _fill_float_state(model.speecht5.decoder.prenet, -13.0)
    _fill_float_state(model.speecht5.decoder.wrapped_decoder, -14.0)
    _fill_float_state(model.text_decoder_postnet, -15.0)
    return model


def _make_hybrid_initialized_fake_tts_model() -> _FakeSpeechT5TTSModel:
    model = _FakeSpeechT5TTSModel()
    _fill_float_state(model.speecht5.encoder.prenet, -21.0)
    _fill_float_state(model.speecht5.encoder.wrapped_encoder, -22.0)
    _fill_float_state(model.speecht5.decoder.prenet, -23.0)
    _fill_float_state(model.speecht5.decoder.wrapped_decoder, -24.0)
    _fill_float_state(model.speech_decoder_postnet, -25.0)
    return model


def _fake_official_bundle_states() -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, object]]:
    components = {
        "shared_wrapped_encoder": {
            "proj.weight": torch.full((8, 1), 3.0),
            "proj.bias": torch.full((8,), 3.5),
        },
        "shared_wrapped_decoder": {
            "weight": torch.eye(8) * 5.0,
            "bias": torch.full((8,), 5.5),
        },
        "speech_encoder_prenet": {
            "weight": torch.full((1, 1), 7.0),
            "bias": torch.full((1,), 7.5),
        },
        "text_encoder_prenet": {
            "weight": torch.full((1, 1), 11.0),
            "bias": torch.full((1,), 11.5),
        },
        "text_decoder_prenet": {
            "weight": torch.full((8, 8), 13.0),
            "bias": torch.full((8,), 13.5),
        },
        "text_decoder_postnet": {
            "lm_head.weight": torch.full((16, 8), 17.0),
        },
        "speech_decoder_prenet": {
            "weight": torch.full((8, 8), 19.0),
            "bias": torch.full((8,), 19.5),
        },
        "speech_decoder_postnet": {
            "weight": torch.full((8, 8), 23.0),
            "bias": torch.full((8,), 23.5),
        },
    }
    metadata = {
        "artifact_type": "speecht5_official_base_hf_aligned_module_bundle",
        "available_components": list(components.keys()),
        "converted_components": {
            component_name: {
                "filename": CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES[component_name],
                "key_count": len(component_state),
            }
            for component_name, component_state in components.items()
        },
        "source_repo_id": "ajyy/SpeechT5",
        "source_checkpoint_file": "speecht5_base.pt",
    }
    return components, metadata


@pytest.fixture
def patch_fake_u3_speecht5(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.models.unified import speecht5_u3_full_share as u3_module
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
        lambda *args, **kwargs: _make_hybrid_initialized_fake_asr_model(),
    )
    monkeypatch.setattr(
        u_full_module,
        "_load_u_full_tts_speecht5_model",
        lambda *args, **kwargs: _make_hybrid_initialized_fake_tts_model(),
    )
    components, metadata = _fake_official_bundle_states()
    monkeypatch.setattr(
        u_full_module,
        "load_converted_official_base_shared_backbone",
        lambda *args, **kwargs: (
            components["shared_wrapped_encoder"],
            components["shared_wrapped_decoder"],
            metadata,
        ),
    )
    monkeypatch.setattr(
        u3_module,
        "load_converted_official_base_module_bundle",
        lambda *args, **kwargs: (components, metadata),
    )


def test_convert_official_speecht5_base_checkpoint_writes_full_module_bundle_artifact(tmp_path: Path) -> None:
    raw_checkpoint_path = tmp_path / "speecht5_base.pt"
    torch.save(
        {
            "args": None,
            "cfg": {"task": {"task": "speech_t5"}},
            "model": {
                "encoder.layer_norm.weight": torch.tensor([1.0, 2.0]),
                "encoder.layer_norm.bias": torch.tensor([3.0, 4.0]),
                "decoder.layers.0.self_attn.k_proj.weight": torch.tensor([[5.0]]),
                "speech_encoder_prenet.mask_emb": torch.tensor([6.0]),
                "text_encoder_prenet.encoder_prenet.0.weight": torch.tensor([[7.0]]),
                "text_decoder_prenet.embed_tokens.weight": torch.tensor([[8.0]]),
                "text_decoder_postnet.output_projection.weight": torch.tensor([[9.0]]),
                "speech_decoder_prenet.decoder_prenet.0.0.prenet.0.0.weight": torch.tensor([[10.0]]),
                "speech_decoder_postnet.feat_out.weight": torch.tensor([[11.0]]),
                "hubert_layer.final_proj.weight": torch.tensor([[12.0]]),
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

    for component_name in (
        "shared_wrapped_encoder",
        "shared_wrapped_decoder",
        "speech_encoder_prenet",
        "text_encoder_prenet",
        "text_decoder_prenet",
        "text_decoder_postnet",
        "speech_decoder_prenet",
        "speech_decoder_postnet",
    ):
        assert component_name in metadata["converted_components"]
        assert (output_dir / CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES[component_name]).exists()
    metadata_path = output_dir / CONVERTED_OFFICIAL_BASE_METADATA_FILENAME
    written_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert written_metadata["artifact_type"] == "speecht5_official_base_hf_aligned_module_bundle"
    assert "hubert_layer.final_proj.weight" in written_metadata["skipped_non_component_raw_model_keys"]


def test_unified_speecht5_u3_full_share_builds_from_official_bundle_and_overwrites_hybrid_edge_modules(
    patch_fake_u3_speecht5: None,
) -> None:
    cfg = _compose_u3_cfg()
    model = UnifiedTask(cfg).build_model()

    assert model.shared_backbone_init_strategy == "official_base_converted"
    assert model.uses_continuous_speaker_conditioning is True
    assert model.speaker_embedding_backend == "wavlm_base_plus_sv"
    assert model.asr_model.speecht5.encoder.wrapped_encoder is model.shared_wrapped_encoder
    assert model.tts_model.speecht5.decoder.wrapped_decoder is model.shared_wrapped_decoder
    assert model.shared_wrapped_encoder.state_dict()["proj.weight"].tolist() == [[3.0]] * 8
    assert model.shared_wrapped_decoder.state_dict()["bias"].tolist() == [5.5] * 8
    assert model.asr_model.speecht5.encoder.prenet.state_dict()["weight"].tolist() == [[7.0]]
    assert model.asr_model.speecht5.decoder.prenet.state_dict()["weight"][0][0].item() == 13.0
    assert model.asr_model.text_decoder_postnet.state_dict()["lm_head.weight"][0][0].item() == 17.0
    assert model.tts_model.speecht5.encoder.prenet.state_dict()["weight"].tolist() == [[11.0]]
    assert model.tts_model.speecht5.decoder.prenet.state_dict()["weight"][0][0].item() == 19.0
    assert model.tts_model.speech_decoder_postnet.state_dict()["weight"][0][0].item() == 23.0
    assert not hasattr(model, "tts_speaker_embedding")
    assert not hasattr(model, "tts_speaker_embedding_projection")
    assert model.official_base_used_components == (
        "shared_wrapped_encoder",
        "shared_wrapped_decoder",
        "speech_encoder_prenet",
        "text_encoder_prenet",
        "text_decoder_prenet",
        "text_decoder_postnet",
        "speech_decoder_prenet",
        "speech_decoder_postnet",
    )
    assert model.official_base_unused_components == ()


def test_unified_speecht5_u3_full_share_asr_route_train_smoke(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u3_speecht5: None,
) -> None:
    cfg = _compose_u3_cfg("experiment.training_modalities=asr")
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


def test_unified_checkpoint_resume_can_skip_optimizer_state(tmp_path: Path) -> None:
    cfg = _compose_u3_task_cfg(
        "experiment.resume_from_checkpoint=true",
        "+experiment.resume_optimizer_state=false",
        f"experiment.checkpoint_path={tmp_path / 'resume.pt'}",
    )
    task = UnifiedTask(cfg)

    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4)

    saved_model = nn.Linear(2, 2)
    with torch.no_grad():
        saved_model.weight.fill_(3.0)
        saved_model.bias.fill_(4.0)
    saved_optimizer = torch.optim.AdamW(saved_model.parameters(), lr=5.0e-4)
    checkpoint_path = tmp_path / "resume.pt"
    torch.save(
        {
            "task_name": "unified_speecht5_u3_full_share",
            "model_name": "unified_speecht5_u3_full_share",
            "model_state_dict": saved_model.state_dict(),
            "optimizer_state_dict": saved_optimizer.state_dict(),
            "completed_steps": 2000,
        },
        checkpoint_path,
    )

    resumed_steps = task._maybe_load_checkpoint(model, optimizer, torch.device("cpu"))

    assert resumed_steps == 2000
    assert torch.allclose(model.weight, torch.full_like(model.weight, 3.0))
    assert torch.allclose(model.bias, torch.full_like(model.bias, 4.0))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-4)


def test_unified_speecht5_u3_full_share_tts_only_freeze_scope_keeps_decoder_prenet_and_postnet_trainable(
    patch_fake_u3_speecht5: None,
) -> None:
    cfg = _compose_u3_cfg(
        "experiment.training_modalities=tts",
        "model.freeze_backbone=true",
    )
    model = UnifiedTask(cfg).build_model()
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert model.trainable_modules == (
        "tts_model.speecht5.decoder.prenet",
        "tts_model.speech_decoder_postnet",
    )
    assert model.future_unfreeze_modules == (
        "shared_wrapped_decoder",
        "shared_wrapped_encoder",
        "tts_model.speecht5.encoder.prenet",
    )
    assert any(name.startswith("tts_model.speecht5.decoder.prenet") for name in trainable_names)
    assert any(name.startswith("tts_model.speech_decoder_postnet") for name in trainable_names)
    assert not any(name.startswith("tts_speaker_embedding") for name in trainable_names)


def test_unified_speecht5_u3_full_share_tts_stage2_freeze_scope_unfreezes_shared_decoder(
    patch_fake_u3_speecht5: None,
) -> None:
    cfg = _compose_u3_cfg(
        "experiment.training_modalities=tts",
        "model=unified_speecht5_u3_full_share_tts_continuation",
        "trainer=phasea_unified_speecht5_u3_tts_continuation",
        "experiment=phasea_unified_speecht5_u3_full_share_tts_continuation",
        "model.freeze_backbone=true",
    )
    model = UnifiedTask(cfg).build_model()
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert model.trainable_modules == (
        "shared_wrapped_decoder",
        "tts_model.speecht5.decoder.prenet",
        "tts_model.speech_decoder_postnet",
    )
    assert model.future_unfreeze_modules == (
        "shared_wrapped_encoder",
        "tts_model.speecht5.encoder.prenet",
    )
    assert any("wrapped_decoder" in name for name in trainable_names)
    assert any(name.startswith("tts_model.speecht5.decoder.prenet") for name in trainable_names)
    assert any(name.startswith("tts_model.speech_decoder_postnet") for name in trainable_names)
    assert not any(name.startswith("shared_wrapped_encoder") for name in trainable_names)


def test_unified_speecht5_u3_full_share_tts_requires_ref_audio_and_ignores_speaker_id(
    patch_fake_u3_speecht5: None,
) -> None:
    cfg = _compose_u3_cfg("model.speaker_embedding_backend=debug_constant")
    model = UnifiedTask(cfg).build_model()

    with pytest.raises(ValueError, match="requires ref_audio"):
        model.forward_tts(_fake_tts_batch())

    ref_audio = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    ref_audio_lens = torch.tensor([4], dtype=torch.long)
    batch_a = _fake_tts_batch()
    batch_a.ref_audio = ref_audio
    batch_a.ref_audio_lens = ref_audio_lens
    batch_b = _fake_tts_batch()
    batch_b.ref_audio = ref_audio.clone()
    batch_b.ref_audio_lens = ref_audio_lens.clone()
    batch_b.speaker_id = torch.tensor([97], dtype=torch.long)

    forward_a = model.forward_tts(batch_a)
    forward_b = model.forward_tts(batch_b)
    generated_a = model.generate_tts(batch_a)
    generated_b = model.generate_tts(batch_b)

    assert torch.allclose(forward_a["mel"], forward_b["mel"])
    assert torch.allclose(generated_a["mel"], generated_b["mel"])
    assert torch.equal(generated_a["predicted_mel_lens"], generated_b["predicted_mel_lens"])


def test_unified_speecht5_u3_full_share_prefers_cached_speaker_embeddings_over_online_extraction(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u3_speecht5: None,
) -> None:
    cfg = _compose_u3_cfg()
    model = UnifiedTask(cfg).build_model()

    monkeypatch.setattr(
        "src.models.baselines.speaker_embeddings.compute_continuous_speaker_embeddings",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("online speaker extraction should be bypassed")),
    )

    batch = _fake_tts_batch()
    batch.speaker_embedding = torch.full((1, 4), 2.5, dtype=torch.float32)

    forward = model.forward_tts(batch)
    generated = model.generate_tts(batch)

    assert forward["mel"].shape[0] == 1
    assert generated["mel"].shape[0] == 1


def test_unified_speecht5_u3_full_share_tts_route_train_smoke_uses_ref_audio(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u3_speecht5: None,
) -> None:
    cfg = _compose_u3_cfg(
        "experiment.training_modalities=tts",
        "model.speaker_embedding_backend=debug_constant",
    )
    task = UnifiedTask(cfg)
    batch = _fake_tts_batch()
    batch.ref_audio = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    batch.ref_audio_lens = torch.tensor([4], dtype=torch.long)

    def _unexpected_asr_loader(*args, **kwargs):
        raise AssertionError("ASR loader should not be built in tts-route training")

    monkeypatch.setattr(task, "build_asr_dataloader", _unexpected_asr_loader)
    monkeypatch.setattr(task, "build_tts_dataloader", lambda shuffle=True, context=None: ([batch], None))

    summary = task.run_train(max_steps=1)

    assert summary["completed_steps"] == 1.0
    assert summary["asr_steps"] == 0.0
    assert summary["tts_steps"] == 1.0
    assert summary["training_modalities"] == "tts"
