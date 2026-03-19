from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

from hydra import compose, initialize_config_dir
import pytest
import torch
from torch import nn

from src.data.batch_types import ASRBatch, TTSBatch
from src.data.collators import ASRBatchMetadata, ASRCollatorOutput
from src.tasks.unified_task import UnifiedTask


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _compose_u1_cfg(*overrides: str):
    return compose_config(
        "task=unified_speecht5_u1_factorized",
        "data=unified_phasea_clean100_holdout_a1_aligned",
        "model=unified_speecht5_u1_factorized",
        "trainer=phasea_unified",
        "experiment=phasea_unified_speecht5_u1_factorized",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.asr.batch_size=1",
        "data.asr.num_workers=0",
        "data.tts.batch_size=1",
        "data.tts.num_workers=0",
        *overrides,
    )


class _FakeSpeechT5Processor:
    def __call__(self, **kwargs):
        if "audio" in kwargs:
            audio = kwargs["audio"]
            max_length = max(len(item) for item in audio)
            input_values = torch.zeros(len(audio), max_length)
            attention_mask = torch.zeros(len(audio), max_length, dtype=torch.long)
            for index, values in enumerate(audio):
                length = len(values)
                input_values[index, :length] = torch.tensor(values, dtype=torch.float32)
                attention_mask[index, :length] = 1
            return {"input_values": input_values, "attention_mask": attention_mask}
        if "text" in kwargs:
            texts = kwargs["text"]
        elif "text_target" in kwargs:
            texts = kwargs["text_target"]
        else:  # pragma: no cover - defensive test helper
            raise AssertionError(f"Unexpected processor call: {sorted(kwargs)}")
        max_length = max(max(len(text), 1) for text in texts)
        input_ids = torch.zeros(len(texts), max_length, dtype=torch.long)
        attention_mask = torch.zeros(len(texts), max_length, dtype=torch.long)
        for index, text in enumerate(texts):
            length = max(len(text), 1)
            input_ids[index, :length] = torch.arange(1, length + 1, dtype=torch.long)
            attention_mask[index, :length] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def batch_decode(self, predicted_ids: torch.Tensor, skip_special_tokens: bool = True) -> list[str]:
        del skip_special_tokens
        return [f"decoded-{index}" for index in range(predicted_ids.shape[0])]


class _FakeEncoderOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state
        self.hidden_states = None
        self.attentions = None


class _FakeWrappedSpeechT5Encoder(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(1, hidden_size)

    def forward(
        self,
        input_values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> _FakeEncoderOutput:
        del attention_mask, kwargs
        source = input_values if input_values is not None else input_ids
        if source is None:
            raise ValueError("Fake SpeechT5 encoder requires input_values or input_ids")
        hidden_states = self.proj(source.float().unsqueeze(-1))
        return _FakeEncoderOutput(hidden_states)


class _FakeSpeechT5EncoderWithPrenet(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.prenet = nn.Linear(1, 1)
        self.wrapped_encoder = _FakeWrappedSpeechT5Encoder(hidden_size)

    def forward(self, *args, **kwargs) -> _FakeEncoderOutput:
        return self.wrapped_encoder(*args, **kwargs)


class _FakeSpeechT5DecoderWithPrenet(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.prenet = nn.Linear(hidden_size, hidden_size)
        self.wrapped_decoder = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.wrapped_decoder(self.prenet(hidden_states))


class _FakeSpeechT5Backbone(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.encoder = _FakeSpeechT5EncoderWithPrenet(hidden_size)
        self.decoder = _FakeSpeechT5DecoderWithPrenet(hidden_size)


class _FakeSpeechT5ASRModel(nn.Module):
    def __init__(self, hidden_size: int = 8, vocab_size: int = 16) -> None:
        super().__init__()
        self.speecht5 = _FakeSpeechT5Backbone(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size)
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
        logits = self.lm_head(hidden_states)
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


class _FakeSpeechT5TTSModel(nn.Module):
    def __init__(self, hidden_size: int = 8, speaker_embedding_dim: int = 4) -> None:
        super().__init__()
        self.speecht5 = _FakeSpeechT5Backbone(hidden_size)
        self.speech_decoder_prenet = nn.Linear(hidden_size, hidden_size)
        self.speech_decoder_postnet = nn.Linear(hidden_size, hidden_size)
        self.mel_head = nn.Linear(hidden_size, 80)
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            speaker_embedding_dim=speaker_embedding_dim,
            reduction_factor=2,
        )

    def _expand_speaker_embeddings(self, speaker_embeddings: torch.Tensor, hidden_size: int) -> torch.Tensor:
        if speaker_embeddings.shape[-1] == hidden_size:
            return speaker_embeddings
        if speaker_embeddings.shape[-1] > hidden_size:
            return speaker_embeddings[..., :hidden_size]
        padding = torch.zeros(
            speaker_embeddings.shape[0],
            hidden_size - speaker_embeddings.shape[-1],
            device=speaker_embeddings.device,
            dtype=speaker_embeddings.dtype,
        )
        return torch.cat([speaker_embeddings, padding], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        speaker_embeddings: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_dict: bool = True,
        **kwargs,
    ):
        del kwargs
        if not return_dict:
            raise ValueError("Fake SpeechT5 TTS model expects return_dict=True")
        if labels is None or speaker_embeddings is None:
            raise ValueError("Fake SpeechT5 TTS model requires labels and speaker embeddings")
        encoder_output = self.speecht5.encoder(input_ids=input_ids, attention_mask=attention_mask)
        target_frames = labels.shape[1]
        hidden_states = encoder_output.last_hidden_state[:, :target_frames, :]
        hidden_states = self.speecht5.decoder(hidden_states)
        hidden_states = hidden_states + self._expand_speaker_embeddings(
            speaker_embeddings,
            hidden_states.shape[-1],
        ).unsqueeze(1)
        hidden_states = self.speech_decoder_postnet(hidden_states)
        spectrogram = self.mel_head(hidden_states)
        loss = spectrogram.mean()
        return SimpleNamespace(loss=loss, spectrogram=spectrogram)

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        speaker_embeddings: torch.Tensor | None = None,
        threshold: float = 0.5,
        minlenratio: float = 0.0,
        maxlenratio: float = 20.0,
        return_output_lengths: bool = False,
        **kwargs,
    ):
        del attention_mask, threshold, minlenratio, kwargs
        if speaker_embeddings is None:
            raise ValueError("Fake SpeechT5 TTS model requires speaker embeddings")
        frame_count = max(1, min(6, int(maxlenratio * max(input_ids.shape[1], 1))))
        hidden_states = self.speecht5.encoder(input_ids=input_ids).last_hidden_state
        hidden_states = self.speecht5.decoder(hidden_states[:, :frame_count, :])
        hidden_states = hidden_states + self._expand_speaker_embeddings(
            speaker_embeddings,
            hidden_states.shape[-1],
        ).unsqueeze(1)
        hidden_states = self.speech_decoder_postnet(hidden_states)
        spectrogram = self.mel_head(hidden_states)
        lengths = [spectrogram.shape[1]] * spectrogram.shape[0]
        if return_output_lengths:
            return spectrogram, lengths
        return spectrogram


def _fake_asr_collated() -> ASRCollatorOutput:
    batch = ASRBatch(
        audio=torch.randn(1, 48),
        audio_lens=torch.tensor([48], dtype=torch.long),
        text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        texts=["anchor aligned asr"],
    )
    metadata = ASRBatchMetadata(
        speaker_id=torch.tensor([0], dtype=torch.long),
        utterance_id=["asr_utt"],
    )
    return ASRCollatorOutput(batch=batch, metadata=metadata)


def _fake_tts_batch() -> TTSBatch:
    return TTSBatch(
        text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        mel=torch.randn(1, 6, 80),
        mel_lens=torch.tensor([6], dtype=torch.long),
        speaker_id=torch.tensor([2], dtype=torch.long),
        texts=["anchor aligned tts"],
    )


@pytest.fixture
def patch_fake_u1_speecht5(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.models.unified import speecht5_u1_factorized as u1_module

    monkeypatch.setattr(
        u1_module,
        "_load_u1_asr_speecht5_processor",
        lambda *args, **kwargs: _FakeSpeechT5Processor(),
    )
    monkeypatch.setattr(
        u1_module,
        "_load_u1_tts_speecht5_processor",
        lambda *args, **kwargs: _FakeSpeechT5Processor(),
    )
    monkeypatch.setattr(
        u1_module,
        "_load_u1_asr_speecht5_model",
        lambda *args, **kwargs: _FakeSpeechT5ASRModel(),
    )
    monkeypatch.setattr(
        u1_module,
        "_load_u1_tts_speecht5_model",
        lambda *args, **kwargs: _FakeSpeechT5TTSModel(),
    )


def test_unified_speecht5_u1_factorized_schedule_supports_explicit_single_route_modes() -> None:
    asr_cfg = _compose_u1_cfg("experiment.training_modalities=asr")
    tts_cfg = _compose_u1_cfg("experiment.training_modalities=tts")
    joint_cfg = _compose_u1_cfg("experiment.training_modalities=joint")

    assert UnifiedTask(asr_cfg)._schedule() == ["asr"]
    assert UnifiedTask(tts_cfg)._schedule() == ["tts"]
    assert UnifiedTask(joint_cfg)._schedule() == ["asr", "tts"]


def test_unified_speecht5_u1_factorized_builds_with_shared_content_trunk_and_native_route_flags(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u1_speecht5: None,
) -> None:
    cfg = _compose_u1_cfg()
    model = UnifiedTask(cfg).build_model()
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert getattr(model, "uses_native_asr_loss", False) is True
    assert getattr(model, "uses_native_tts_loss", False) is True
    assert getattr(model, "uses_generate_asr", False) is True
    assert hasattr(model, "shared_content_trunk")
    assert any(name.startswith("shared_content_trunk") for name in trainable_names)
    assert any(name.startswith("asr_model.speecht5.decoder") for name in trainable_names)
    assert any(name.startswith("tts_speaker_embedding") for name in trainable_names)
    assert any(name.startswith("tts_model.speech_decoder_postnet") for name in trainable_names)


def test_unified_speecht5_u1_factorized_asr_only_route_matches_a1_decoder_only_freeze_scope(
    patch_fake_u1_speecht5: None,
) -> None:
    cfg = _compose_u1_cfg("experiment.training_modalities=asr")
    model = UnifiedTask(cfg).build_model()
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert model.trainable_modules == ("asr_model.speecht5.decoder",)
    assert model.future_unfreeze_modules == ("asr_model.speecht5.encoder",)
    assert any(name.startswith("asr_model.speecht5.decoder") for name in trainable_names)
    assert not any(name.startswith("shared_content_trunk") for name in trainable_names)
    assert not any(name.startswith("tts_model") for name in trainable_names)
    assert not any(name.startswith("tts_speaker_embedding") for name in trainable_names)


def test_unified_speecht5_u1_factorized_asr_only_route_train_smoke_skips_tts_loader(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u1_speecht5: None,
) -> None:
    cfg = _compose_u1_cfg("experiment.training_modalities=asr")
    task = UnifiedTask(cfg)

    def _unexpected_tts_loader(*args, **kwargs):
        raise AssertionError("TTS loader should not be built in asr-only-route training")

    monkeypatch.setattr(task, "build_asr_dataloader", lambda shuffle=True, context=None: ([_fake_asr_collated()], None))
    monkeypatch.setattr(task, "build_tts_dataloader", _unexpected_tts_loader)

    summary = task.run_train(max_steps=1)

    assert summary["completed_steps"] == 1.0
    assert summary["asr_steps"] == 1.0
    assert summary["tts_steps"] == 0.0
    assert summary["training_modalities"] == "asr"


def test_unified_speecht5_u1_factorized_tts_only_route_train_smoke_skips_asr_loader(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u1_speecht5: None,
) -> None:
    cfg = _compose_u1_cfg("experiment.training_modalities=tts")
    task = UnifiedTask(cfg)

    def _unexpected_asr_loader(*args, **kwargs):
        raise AssertionError("ASR loader should not be built in tts-only-route training")

    monkeypatch.setattr(task, "build_asr_dataloader", _unexpected_asr_loader)
    monkeypatch.setattr(task, "build_tts_dataloader", lambda shuffle=True, context=None: ([_fake_tts_batch()], None))

    summary = task.run_train(max_steps=1)

    assert summary["completed_steps"] == 1.0
    assert summary["asr_steps"] == 0.0
    assert summary["tts_steps"] == 1.0
    assert summary["training_modalities"] == "tts"


def test_unified_speecht5_u1_factorized_writes_readout_checkpoint_at_matched_step(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u1_speecht5: None,
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "unified_u1.pt"
    cfg = _compose_u1_cfg(
        "experiment.training_modalities=asr",
        f"experiment.checkpoint_path={checkpoint_path}",
        "experiment.readout_steps=[1]",
    )
    task = UnifiedTask(cfg)

    monkeypatch.setattr(task, "build_asr_dataloader", lambda shuffle=True, context=None: ([_fake_asr_collated()], None))
    monkeypatch.setattr(task, "build_tts_dataloader", lambda shuffle=True, context=None: ([_fake_tts_batch()], None))

    summary = task.run_train(max_steps=1)

    readout_path = checkpoint_path.with_name("unified_u1_step1.pt")
    assert checkpoint_path.exists()
    assert readout_path.exists()
    assert summary["readout_checkpoint_count"] == 1.0
    assert json.loads(str(summary["readout_checkpoint_paths"])) == [str(readout_path)]


def test_unified_speecht5_u1_factorized_skips_readout_without_checkpoint_path(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u1_speecht5: None,
) -> None:
    cfg = _compose_u1_cfg(
        "experiment.training_modalities=tts",
        "experiment.readout_steps=[1]",
    )
    task = UnifiedTask(cfg)

    monkeypatch.setattr(task, "build_asr_dataloader", lambda shuffle=True, context=None: ([_fake_asr_collated()], None))
    monkeypatch.setattr(task, "build_tts_dataloader", lambda shuffle=True, context=None: ([_fake_tts_batch()], None))

    summary = task.run_train(max_steps=1)

    assert summary["readout_checkpoint_count"] == 0.0
    assert json.loads(str(summary["readout_checkpoint_paths"])) == []


def test_unified_speecht5_u1_factorized_skips_unmatched_readout_step(
    monkeypatch: pytest.MonkeyPatch,
    patch_fake_u1_speecht5: None,
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "unified_u1.pt"
    cfg = _compose_u1_cfg(
        "experiment.training_modalities=asr",
        f"experiment.checkpoint_path={checkpoint_path}",
        "experiment.readout_steps=[2]",
    )
    task = UnifiedTask(cfg)

    monkeypatch.setattr(task, "build_asr_dataloader", lambda shuffle=True, context=None: ([_fake_asr_collated()], None))
    monkeypatch.setattr(task, "build_tts_dataloader", lambda shuffle=True, context=None: ([_fake_tts_batch()], None))

    summary = task.run_train(max_steps=1)

    assert checkpoint_path.exists()
    assert not checkpoint_path.with_name("unified_u1_step1.pt").exists()
    assert summary["readout_checkpoint_count"] == 0.0
    assert json.loads(str(summary["readout_checkpoint_paths"])) == []
