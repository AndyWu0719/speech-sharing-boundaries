from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import pytest
import torch
from torch import nn
import torchaudio

from src.data.libritts import LibriTTSDataset
from src.data.collators import TTSCollator
from src.tasks.tts_task import TTSTask, _move_tts_batch
from src.evaluate import run as run_evaluate_entrypoint


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _build_u4_libritts_fixture(root: Path) -> Path:
    sample_rate_hz = 16000
    utterances = [
        ("41", "12", "41_12_000001", "hello from speaker one", 180.0, 0.24),
        ("41", "12", "41_12_000002", "another sentence from one", 220.0, 0.27),
        ("42", "15", "42_15_000001", "hello from speaker two", 260.0, 0.23),
    ]
    for speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in utterances:
        chapter_root = root / "train-clean-100" / speaker_id / chapter_id
        chapter_root.mkdir(parents=True, exist_ok=True)
        steps = int(sample_rate_hz * duration_s)
        waveform = torch.sin(torch.linspace(0, frequency_hz, steps=steps)).unsqueeze(0)
        torchaudio.save(str(chapter_root / f"{utterance_id}.wav"), waveform, sample_rate_hz)
        (chapter_root / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def test_tts_batch_preserves_raw_texts_through_collate_and_move() -> None:
    tokenizer = TTSCollator(tokenizer=TTSTask(compose_config()).tokenizer)
    items = [
        SimpleNamespace(
            text="alpha text",
            mel=torch.zeros(4, 80),
            speaker_id=11,
            utterance_id="utt_a",
            ref_audio=None,
            ref_mel=None,
        ),
        SimpleNamespace(
            text="beta text",
            mel=torch.zeros(3, 80),
            speaker_id=12,
            utterance_id="utt_b",
            ref_audio=None,
            ref_mel=None,
        ),
    ]

    batch = tokenizer(items)
    moved = _move_tts_batch(batch, torch.device("cpu"))

    assert batch.texts == ["alpha text", "beta text"]
    assert moved.texts == ["alpha text", "beta text"]


def test_libritts_speaker_id_mode_is_real_and_dense_index_differs(tmp_path: Path) -> None:
    corpus_root = _build_u4_libritts_fixture(tmp_path / "libritts")
    stable_dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend="default",
        reference_mode="none",
        speaker_id_mode="stable_corpus_id",
    )
    dense_dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend="default",
        reference_mode="none",
        speaker_id_mode="dense_index",
    )

    stable_ids = {stable_dataset[index].utterance_id: stable_dataset[index].speaker_id for index in range(len(stable_dataset))}
    dense_ids = {dense_dataset[index].utterance_id: dense_dataset[index].speaker_id for index in range(len(dense_dataset))}

    assert stable_ids["41_12_000001"] == 41
    assert stable_ids["42_15_000001"] == 42
    assert dense_ids["41_12_000001"] == dense_ids["41_12_000002"] == 0
    assert dense_ids["42_15_000001"] == 1


def test_libritts_speecht5_mel_backend_honors_explicit_processor_cache_contract(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_u4_libritts_fixture(tmp_path / "libritts")
    cache_dir = tmp_path / "hf-cache"
    calls: list[tuple[str, bool, str | None]] = []

    class FakeFeatureExtractor:
        def __call__(self, *, audio_target, sampling_rate, return_tensors):
            assert sampling_rate == 16000
            assert return_tensors == "pt"
            frames = max(1, len(audio_target) // 256)
            return {"input_values": torch.zeros(1, frames, 80)}

    monkeypatch.setattr(
        "src.data.libritts._load_speecht5_tts_feature_extractor",
        lambda name_or_path, *, local_files_only, cache_dir: (
            calls.append((name_or_path, local_files_only, cache_dir)) or FakeFeatureExtractor()
        ),
    )

    dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend="speecht5_tts",
        reference_mode="none",
        speecht5_processor_name_or_path="custom/speecht5_tts",
        speecht5_local_files_only=True,
        speecht5_cache_dir=cache_dir,
    )

    item = dataset[0]

    assert calls == [("custom/speecht5_tts", True, str(cache_dir))]
    assert item.mel.ndim == 2
    assert item.mel.shape[1] == 80


def test_tts_speecht5_warmstart_u4a_builds_with_processor_texts_and_freeze_controls(monkeypatch) -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_u4a",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_u4a",
    )

    from src.models.baselines import tts_speecht5_warmstart_u4a as warmstart_module

    class FakeProcessor:
        pass

    class FakeBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Linear(4, 4)
            self.speech_decoder_prenet = torch.nn.Linear(4, 4)
            self.speech_decoder_postnet = torch.nn.Linear(4, 4)
            self.config = SimpleNamespace(
                speaker_embedding_dim=512,
                reduction_factor=2,
                max_speech_positions=2560,
            )

        def forward(self, *args, **kwargs):
            raise NotImplementedError

    processor_calls: list[tuple[str, bool, str | None]] = []
    model_calls: list[tuple[str, bool, str | None]] = []

    def fake_load_processor(name_or_path: str, *, local_files_only: bool, cache_dir: str | None):
        processor_calls.append((name_or_path, local_files_only, cache_dir))
        return FakeProcessor()

    def fake_load_model(name_or_path: str, *, local_files_only: bool, cache_dir: str | None):
        model_calls.append((name_or_path, local_files_only, cache_dir))
        return FakeBackbone()

    monkeypatch.setattr(warmstart_module, "_load_u4_speecht5_processor", fake_load_processor)
    monkeypatch.setattr(warmstart_module, "_load_u4_speecht5_model", fake_load_model)

    model = TTSTask(cfg).build_model()

    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert processor_calls == [("microsoft/speecht5_tts", True, None)]
    assert model_calls == [("microsoft/speecht5_tts", True, None)]
    assert getattr(model, "uses_processor_texts", False) is True
    assert getattr(model, "uses_native_train_loss", False) is True
    assert getattr(model, "uses_warmstart_pretrained_backbone", False) is True
    assert any(name.startswith("speaker_embedding") for name in trainable_names)
    assert any(name.startswith("speaker_embedding_projection") for name in trainable_names)
    assert any(name.startswith("model.speech_decoder_postnet") for name in trainable_names)
    assert not any(name.startswith("model.encoder") for name in trainable_names)


def test_tts_task_reuses_dataset_instance_across_epochs_when_enabled(monkeypatch, tmp_path: Path) -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_u4a",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_u4a",
        f"data.dataset_root={tmp_path / 'libritts'}",
    )
    task = TTSTask(cfg)

    created: list[object] = []

    class FakeDataset:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            created.append(self)

    monkeypatch.setattr("src.tasks.tts_task.LibriTTSDataset", FakeDataset)

    first = task.build_dataset()
    second = task.build_dataset()

    assert first is second
    assert len(created) == 1


def test_tts_task_dataset_reuse_preserves_real_dataset_semantics(tmp_path: Path) -> None:
    corpus_root = _build_u4_libritts_fixture(tmp_path / "libritts")
    reuse_cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_u4a",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_u4a",
        f"data.dataset_root={corpus_root}",
        "data.reuse_dataset_instance_across_epochs=true",
    )
    no_reuse_cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_u4a",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_u4a",
        f"data.dataset_root={corpus_root}",
        "data.reuse_dataset_instance_across_epochs=false",
    )

    reuse_dataset = TTSTask(reuse_cfg).build_dataset()
    no_reuse_dataset = TTSTask(no_reuse_cfg).build_dataset()

    reuse_items = [(item.utterance_id, item.text, item.speaker_id) for item in reuse_dataset]
    no_reuse_items = [(item.utterance_id, item.text, item.speaker_id) for item in no_reuse_dataset]

    assert reuse_items == no_reuse_items


def test_tts_task_worker_only_dataloader_tuning_is_omitted_when_num_workers_zero(tmp_path: Path) -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_u4a",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_u4a",
        f"data.dataset_root={tmp_path / 'libritts'}",
        "data.num_workers=0",
        "data.persistent_workers=true",
        "data.prefetch_factor=8",
    )

    kwargs = TTSTask(cfg)._build_dataloader_kwargs(
        shuffle=True,
        collate_fn=lambda items: items,
    )

    assert kwargs["num_workers"] == 0
    assert "persistent_workers" not in kwargs
    assert "prefetch_factor" not in kwargs


def test_tts_task_rejects_non_positive_prefetch_factor_when_workers_enabled(tmp_path: Path) -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_u4a",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_u4a",
        f"data.dataset_root={tmp_path / 'libritts'}",
        "data.num_workers=2",
        "data.prefetch_factor=0",
    )

    with pytest.raises(ValueError, match="prefetch_factor must be positive"):
        TTSTask(cfg)._build_dataloader_kwargs(
            shuffle=True,
            collate_fn=lambda items: items,
        )


def test_tts_warmstart_u4a_one_step_train_smoke_uses_native_loss_and_updates_parameters(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_u4_libritts_fixture(tmp_path / "libritts")
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_u4a",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_u4a",
        f"data.dataset_root={corpus_root}",
        "data.batch_size=1",
        "data.num_workers=0",
        "data.pin_memory=false",
        "trainer.learning_rate=1e-2",
        "trainer.min_learning_rate=1e-2",
        "trainer.warmup_steps=0",
    )

    from src.models.baselines import tts_speecht5_warmstart_u4a as warmstart_module

    processor_calls: list[tuple[str, ...]] = []
    fake_backbones: list[torch.nn.Module] = []

    class FakeProcessor:
        def __call__(self, *, text, return_tensors, padding):
            assert return_tensors == "pt"
            assert padding is True
            processor_calls.append(tuple(text))
            batch_size = len(text)
            return {
                "input_ids": torch.ones(batch_size, 4, dtype=torch.long),
                "attention_mask": torch.ones(batch_size, 4, dtype=torch.long),
            }

    class FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(4, 4)
            self.speech_decoder_prenet = nn.Linear(4, 4)
            self.speech_decoder_postnet = nn.Linear(4, 4)
            self.config = SimpleNamespace(
                speaker_embedding_dim=512,
                reduction_factor=2,
                max_speech_positions=2560,
            )
            self.last_labels = None

        def forward(self, *, input_ids, attention_mask, speaker_embeddings, labels, return_dict):
            del input_ids, attention_mask
            assert return_dict is True
            self.last_labels = labels.detach().clone()
            spectrogram = labels.masked_fill(labels == -100.0, 0.0) + self.speech_decoder_postnet.weight.mean()
            loss = self.speech_decoder_postnet.weight.pow(2).mean() + speaker_embeddings.pow(2).mean()
            return SimpleNamespace(spectrogram=spectrogram, loss=loss)

    monkeypatch.setattr(
        warmstart_module,
        "_load_u4_speecht5_processor",
        lambda name_or_path, *, local_files_only, cache_dir: FakeProcessor(),
    )
    monkeypatch.setattr(
        warmstart_module,
        "_load_u4_speecht5_model",
        lambda name_or_path, *, local_files_only, cache_dir: (fake_backbones.append(FakeBackbone()) or fake_backbones[-1]),
    )

    captured: dict[str, torch.Tensor | object] = {}
    original_build_model = TTSTask.build_model

    def patched_build_model(self):
        model = original_build_model(self)
        captured["model"] = model
        captured["speaker_embedding_before"] = model.speaker_embedding.weight.detach().cpu().clone()
        return model

    monkeypatch.setattr(TTSTask, "build_model", patched_build_model)

    summary = TTSTask(cfg).run_train(max_steps=1)

    model = captured["model"]
    assert processor_calls
    assert all(isinstance(text, str) and text for text in processor_calls[0])
    assert summary["completed_steps"] == pytest.approx(1.0)
    assert summary["train_loss_source"] == "native_model_loss"
    assert summary["last_native_model_loss"] > 0.0
    assert not torch.allclose(captured["speaker_embedding_before"], model.speaker_embedding.weight.detach().cpu())
    assert fake_backbones[0].last_labels is not None
    assert fake_backbones[0].last_labels.shape[1] % 2 == 0


def test_evaluate_run_reaches_checkpointless_u4_eval(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_u4_libritts_fixture(tmp_path / "libritts")
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout_repair_u4a",
        "model=tts_speecht5_warmstart_u4a",
        "experiment=phasea_tts_warmstart_u4a_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=1",
        "data.num_workers=0",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        "data.eval_split=train-clean-100",
        "experiment.eval_batches=1",
        "experiment.tts_intelligibility_backend=debug_constant_blank_asr",
        "experiment.tts_waveform_backend=speecht5_hifigan",
    )

    class FakeWarmstartModel(torch.nn.Module):
        uses_native_train_loss = True
        uses_processor_texts = True

        def eval(self):
            return self

        def to(self, device):
            return self

        def forward(
            self,
            *,
            text_tokens: torch.Tensor,
            text_lens: torch.Tensor,
            mel_lens: torch.Tensor | None,
            speaker_id: torch.Tensor,
            texts: list[str] | None = None,
            ref_audio: torch.Tensor | None = None,
            ref_audio_lens: torch.Tensor | None = None,
            ref_mel: torch.Tensor | None = None,
            ref_mel_lens: torch.Tensor | None = None,
            mel: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            del text_tokens, text_lens, speaker_id, texts, ref_audio, ref_audio_lens, ref_mel, ref_mel_lens
            assert mel is not None
            assert mel_lens is not None
            return {
                "mel": mel.clone(),
                "loss": torch.zeros((), device=mel.device),
            }

        def generate(
            self,
            *,
            text_tokens: torch.Tensor,
            text_lens: torch.Tensor,
            speaker_id: torch.Tensor,
            texts: list[str] | None = None,
            ref_audio: torch.Tensor | None = None,
            ref_audio_lens: torch.Tensor | None = None,
            ref_mel: torch.Tensor | None = None,
            ref_mel_lens: torch.Tensor | None = None,
            max_frames: int | None = None,
        ) -> dict[str, torch.Tensor]:
            del text_tokens, text_lens, speaker_id, ref_audio, ref_audio_lens, ref_mel, ref_mel_lens
            assert texts is not None
            assert max_frames is None or max_frames > 0
            batch_size = len(texts)
            predicted_mel_lens = torch.full((batch_size,), 12, dtype=torch.long)
            return {
                "mel": torch.zeros(batch_size, 12, 80),
                "predicted_mel_lens": predicted_mel_lens,
            }

    original_build_model = TTSTask.build_model

    def patched_build_model(self):
        if str(self.cfg.model.name) == "tts_speecht5_warmstart_u4a":
            return FakeWarmstartModel()
        return original_build_model(self)

    monkeypatch.setattr(TTSTask, "build_model", patched_build_model)
    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_speecht5_hifigan_vocoder",
        lambda: (lambda spectrogram: torch.ones(spectrogram.shape[0], 2560)),
        raising=False,
    )
    monkeypatch.setattr(
        "src.tasks.tts_task.summarize_generated_tts_outputs",
        lambda *args, **kwargs: {"tts_asr_backend": "debug_constant_blank_asr", "tts_asr_wer": 1.0, "tts_asr_cer": 1.0},
    )

    summary = run_evaluate_entrypoint(cfg)

    assert "task: tts_only" in summary
    assert "status: completed" in summary
    assert "model_family: tts_only" in summary
    assert "checkpoint_path: " in summary
    assert "tts_artifact_root: outputs/phasea_tts_warmstart_u4a_eval_tts_speecht5_warmstart_u4a_artifacts" in summary
