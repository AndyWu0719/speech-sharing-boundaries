import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torchaudio
from hydra import compose, initialize_config_dir

from src.data.collators import TTSCollator
from src.data.libritts import LibriTTSDataset
from src.data.tokenizer import GraphemeTokenizer
from src.models.baselines.tts_speecht5_external_control import SpeechT5ExternalControlModel
from src.models.baselines.tts_speecht5_faithful_u3 import TTSSpeechT5FaithfulU3Model
from src.tasks.tts_task import TTSTask, run_tts_evaluation


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _build_same_speaker_reference_libritts(root: Path) -> Path:
    sample_rate_hz = 16000
    utterances = [
        ("41", "12", "41_12_000001", "first speaker anchor", 180.0, 0.40),
        ("41", "12", "41_12_000002", "first speaker heldout", 260.0, 0.32),
        ("42", "15", "42_15_000001", "second speaker anchor", 220.0, 0.38),
        ("42", "15", "42_15_000002", "second speaker heldout", 300.0, 0.29),
    ]
    for speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in utterances:
        chapter_root = root / "train-clean-100" / speaker_id / chapter_id
        chapter_root.mkdir(parents=True, exist_ok=True)
        steps = int(sample_rate_hz * duration_s)
        waveform = torch.sin(torch.linspace(0, frequency_hz, steps=steps)).unsqueeze(0)
        torchaudio.save(str(chapter_root / f"{utterance_id}.wav"), waveform, sample_rate_hz)
        (chapter_root / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def test_libritts_same_speaker_audio_reference_uses_different_utterance(tmp_path: Path) -> None:
    corpus_root = _build_same_speaker_reference_libritts(tmp_path / "libritts")
    dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend="speecht5_tts",
        reference_mode="same_speaker_audio",
        reference_splits=("train-clean-100",),
    )

    item = dataset[0]
    target_audio, _ = torchaudio.load(
        corpus_root / "train-clean-100" / "41" / "12" / f"{item.utterance_id}.wav"
    )

    assert item.ref_audio is not None
    assert item.ref_audio.ndim == 1
    assert not torch.allclose(item.ref_audio[: min(item.ref_audio.numel(), target_audio.numel())], target_audio.squeeze(0)[: min(item.ref_audio.numel(), target_audio.numel())])


def test_libritts_same_speaker_audio_filters_items_without_different_reference_after_exclusion(tmp_path: Path) -> None:
    corpus_root = _build_same_speaker_reference_libritts(tmp_path / "libritts")
    manifest_path = tmp_path / "holdout.tsv"
    manifest_path.write_text("utterance_id\tsplit\n41_12_000002\ttrain-clean-100\n")

    dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend="speecht5_tts",
        reference_mode="same_speaker_audio",
        reference_splits=("train-clean-100",),
        exclude_manifest=manifest_path,
    )

    utterance_ids = [dataset[index].utterance_id for index in range(len(dataset))]
    assert utterance_ids == ["42_15_000001", "42_15_000002"]
    assert getattr(dataset, "filtered_missing_reference_count", 0) == 1


def test_libritts_same_speaker_audio_raises_early_if_no_valid_references_remain(tmp_path: Path) -> None:
    corpus_root = _build_same_speaker_reference_libritts(tmp_path / "libritts")
    manifest_path = tmp_path / "holdout.tsv"
    manifest_path.write_text(
        "utterance_id\tsplit\n41_12_000002\ttrain-clean-100\n42_15_000001\ttrain-clean-100\n42_15_000002\ttrain-clean-100\n"
    )

    with pytest.raises(ValueError, match="No LibriTTS utterances remain after same-speaker reference eligibility filtering"):
        LibriTTSDataset(
            corpus_root,
            split="train-clean-100",
            sample_rate_hz=16000,
            n_fft=1024,
            hop_length=256,
            win_length=1024,
            n_mels=80,
            mel_backend="speecht5_tts",
            reference_mode="same_speaker_audio",
            reference_splits=("train-clean-100",),
            exclude_manifest=manifest_path,
        )


def test_libritts_same_speaker_audio_loads_cached_speaker_embeddings_from_reference_path(tmp_path: Path) -> None:
    corpus_root = _build_same_speaker_reference_libritts(tmp_path / "libritts")
    cache_root = tmp_path / "speaker_cache"
    cached_vectors = {
        "41_12_000001": torch.full((1, 8), 0.1),
        "41_12_000002": torch.full((1, 8), 0.2),
        "42_15_000001": torch.full((1, 8), 0.3),
        "42_15_000002": torch.full((1, 8), 0.4),
    }
    for utterance_id, embedding in cached_vectors.items():
        speaker_id, chapter_id, *_ = utterance_id.split("_")
        cache_path = cache_root / "train-clean-100" / speaker_id / chapter_id / f"{utterance_id}.pt"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"speaker_embedding": embedding}, cache_path)

    dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend="speecht5_tts",
        reference_mode="same_speaker_audio",
        reference_splits=("train-clean-100",),
        speaker_embedding_cache_dir=cache_root,
    )

    item = dataset[0]

    assert item.utterance_id == "41_12_000001"
    assert item.speaker_embedding is not None
    assert torch.allclose(item.speaker_embedding, cached_vectors["41_12_000002"].squeeze(0))

    batch = TTSCollator(GraphemeTokenizer())([dataset[0], dataset[1]])
    assert batch.speaker_embedding is not None
    assert batch.speaker_embedding.shape == (2, 8)


def test_run_external_speecht5_control_eval_reports_diagnostics(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_same_speaker_reference_libritts(tmp_path / "libritts")
    artifact_root = tmp_path / "speecht5_control_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout_repair_u3",
        "model=tts_speecht5_external_control",
        "experiment=phasea_tts_speecht5_control_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=2",
        "data.num_workers=0",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        "data.eval_split=train-clean-100",
        "data.reference_splits=[train-clean-100]",
        "model.speaker_embedding_backend=debug_constant",
        "experiment.eval_batches=1",
        "experiment.tts_eval_profile=fast",
        f"experiment.artifact_root={artifact_root}",
    )

    class FakeExternalControlModel(torch.nn.Module):
        is_external_control = True
        uses_continuous_speaker_conditioning = True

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
            ref_audio: torch.Tensor | None = None,
            ref_audio_lens: torch.Tensor | None = None,
            ref_mel: torch.Tensor | None = None,
            ref_mel_lens: torch.Tensor | None = None,
            mel: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            assert ref_audio is not None
            assert ref_audio_lens is not None
            assert mel is not None
            return {"mel": mel.clone()}

        def generate(
            self,
            *,
            text_tokens: torch.Tensor,
            text_lens: torch.Tensor,
            speaker_id: torch.Tensor,
            ref_audio: torch.Tensor | None = None,
            ref_audio_lens: torch.Tensor | None = None,
            ref_mel: torch.Tensor | None = None,
            ref_mel_lens: torch.Tensor | None = None,
            max_frames: int | None = None,
        ) -> dict[str, torch.Tensor]:
            assert ref_audio is not None
            assert ref_audio_lens is not None
            batch_size = text_tokens.shape[0]
            predicted_lens = torch.full((batch_size,), 48, dtype=torch.long, device=text_tokens.device)
            return {
                "mel": torch.zeros(batch_size, 48, 80, device=text_tokens.device),
                "predicted_mel_lens": predicted_lens,
            }

    original_build_model = TTSTask.build_model

    def patched_build_model(self):
        if str(self.cfg.model.name) == "tts_speecht5_external_control":
            return FakeExternalControlModel()
        return original_build_model(self)

    class FakeVocoder:
        def __call__(self, spectrogram: torch.Tensor) -> torch.Tensor:
            return torch.ones(spectrogram.shape[0], 2560)

    transcriptions = iter(
        [
            ["first speaker anchor", "second speaker anchor"],
            ["", ""],
        ]
    )

    monkeypatch.setattr(TTSTask, "build_model", patched_build_model)
    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_speecht5_hifigan_vocoder",
        lambda: FakeVocoder(),
        raising=False,
    )
    monkeypatch.setattr(
        "src.evaluation.tts_metrics.transcribe_waveforms_with_asr_backend",
        lambda waveforms, sample_rate_hz, backend_name: next(transcriptions),
    )

    summary = run_tts_evaluation(cfg)

    assert summary["status"] == "completed"
    assert summary["tts_waveform_backend"] == "speecht5_hifigan"
    assert "teacher_forced_tts_asr_wer" in summary
    assert "free_running_tts_asr_wer" in summary
    assert summary["teacher_forced_tts_asr_wer"] < summary["free_running_tts_asr_wer"]
    assert summary["tts_artifact_count"] >= 1
    assert any(path.suffix == ".wav" for path in artifact_root.rglob("*"))


def test_external_speecht5_control_teacher_forced_labels_align_to_reduction_factor(monkeypatch) -> None:
    class FakeProcessor:
        def __call__(self, *, text, return_tensors, padding):
            assert return_tensors == "pt"
            assert padding is True
            batch_size = len(text)
            return {
                "input_ids": torch.ones(batch_size, 4, dtype=torch.long),
                "attention_mask": torch.ones(batch_size, 4, dtype=torch.long),
            }

    class FakeSpeechT5Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(reduction_factor=2)
            self.last_labels = None

        def eval(self):
            return self

        def to(self, device):
            return self

        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            speaker_embeddings: torch.Tensor,
            labels: torch.Tensor,
            return_dict: bool,
        ):
            assert return_dict is True
            self.last_labels = labels.detach().cpu()
            if labels.shape[1] % 2 != 0:
                raise RuntimeError(
                    f"The size of tensor a ({labels.shape[1]}) must match the size of tensor b ({labels.shape[1] - 1}) "
                    "at non-singleton dimension 1"
                )
            return SimpleNamespace(
                spectrogram=torch.zeros(labels.shape[0], labels.shape[1], labels.shape[2], device=labels.device),
                loss=torch.tensor(0.25, device=labels.device),
            )

    fake_model = FakeSpeechT5Model()
    monkeypatch.setattr(
        "src.models.baselines.tts_speecht5_external_control._load_external_speecht5_processor",
        lambda: FakeProcessor(),
    )
    monkeypatch.setattr(
        "src.models.baselines.tts_speecht5_external_control._load_external_speecht5_model",
        lambda: fake_model,
    )

    model = SpeechT5ExternalControlModel(
        grapheme_tokenizer=GraphemeTokenizer(),
        speaker_embedding_backend="debug_constant",
        speaker_embedding_dim=8,
        sample_rate_hz=16000,
    )
    mel = torch.randn(1, 5, 80)
    output = model(
        text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        mel=mel,
        mel_lens=torch.tensor([5], dtype=torch.long),
        speaker_id=torch.tensor([1], dtype=torch.long),
        ref_audio=torch.randn(1, 3200),
        ref_audio_lens=torch.tensor([3200], dtype=torch.long),
    )

    assert fake_model.last_labels is not None
    assert fake_model.last_labels.shape[1] == 6
    assert torch.all(fake_model.last_labels[:, 5:, :] == -100.0)
    assert output["mel"].shape == mel.shape


def test_external_speecht5_control_prefers_cached_speaker_embeddings_over_online_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcessor:
        def __call__(self, *, text, return_tensors, padding):
            assert return_tensors == "pt"
            assert padding is True
            batch_size = len(text)
            return {
                "input_ids": torch.ones(batch_size, 4, dtype=torch.long),
                "attention_mask": torch.ones(batch_size, 4, dtype=torch.long),
            }

    class FakeSpeechT5Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(reduction_factor=2)
            self.last_speaker_embeddings = None

        def eval(self):
            return self

        def to(self, device):
            return self

        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            speaker_embeddings: torch.Tensor,
            labels: torch.Tensor,
            return_dict: bool,
        ):
            assert return_dict is True
            self.last_speaker_embeddings = speaker_embeddings.detach().cpu()
            return SimpleNamespace(
                spectrogram=torch.zeros(labels.shape[0], labels.shape[1], labels.shape[2], device=labels.device),
                loss=torch.tensor(0.25, device=labels.device),
            )

    fake_model = FakeSpeechT5Model()
    monkeypatch.setattr(
        "src.models.baselines.tts_speecht5_external_control._load_external_speecht5_processor",
        lambda: FakeProcessor(),
    )
    monkeypatch.setattr(
        "src.models.baselines.tts_speecht5_external_control._load_external_speecht5_model",
        lambda: fake_model,
    )
    monkeypatch.setattr(
        "src.models.baselines.speaker_embeddings.compute_continuous_speaker_embeddings",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("online speaker extraction should be bypassed")),
    )

    model = SpeechT5ExternalControlModel(
        grapheme_tokenizer=GraphemeTokenizer(),
        speaker_embedding_backend="wavlm_base_plus_sv",
        speaker_embedding_dim=8,
        sample_rate_hz=16000,
    )
    mel = torch.randn(1, 5, 80)
    cached_speaker_embedding = torch.full((1, 8), 1.25)
    output = model(
        text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        mel=mel,
        mel_lens=torch.tensor([5], dtype=torch.long),
        speaker_id=torch.tensor([1], dtype=torch.long),
        speaker_embedding=cached_speaker_embedding,
    )

    assert output["mel"].shape == mel.shape
    assert fake_model.last_speaker_embeddings is not None
    assert torch.allclose(
        fake_model.last_speaker_embeddings,
        torch.nn.functional.normalize(cached_speaker_embedding, dim=-1),
    )


def test_tts_faithful_u3_teacher_forced_labels_align_to_reduction_factor(monkeypatch) -> None:
    class FakeSpeechT5Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(reduction_factor=2)
            self.last_labels = None

        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            speaker_embeddings: torch.Tensor,
            labels: torch.Tensor,
            return_dict: bool,
        ):
            assert return_dict is True
            self.last_labels = labels.detach().cpu()
            if labels.shape[1] % 2 != 0:
                raise RuntimeError(
                    f"The size of tensor a ({labels.shape[1]}) must match the size of tensor b ({labels.shape[1] - 1}) "
                    "at non-singleton dimension 1"
                )
            return SimpleNamespace(
                spectrogram=torch.zeros(labels.shape[0], labels.shape[1], labels.shape[2], device=labels.device),
                loss=torch.tensor(0.75, device=labels.device),
            )

    fake_model = FakeSpeechT5Model()
    model = TTSSpeechT5FaithfulU3Model.__new__(TTSSpeechT5FaithfulU3Model)
    torch.nn.Module.__init__(model)
    model.speaker_embedding_dim = 8
    model.speaker_embedding_backend = "debug_constant"
    model.stop_threshold = 0.5
    model.minlenratio = 0.0
    model.maxlenratio = 20.0
    model.max_speech_positions = 128
    model.sample_rate_hz = 16000
    model.uses_guided_attention_loss = True
    model.model = fake_model

    mel = torch.randn(1, 5, 80)
    output = model(
        text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        mel=mel,
        mel_lens=torch.tensor([5], dtype=torch.long),
        speaker_id=torch.tensor([1], dtype=torch.long),
        ref_audio=torch.randn(1, 3200),
        ref_audio_lens=torch.tensor([3200], dtype=torch.long),
    )

    assert fake_model.last_labels is not None
    assert fake_model.last_labels.shape[1] == 6
    assert torch.all(fake_model.last_labels[:, 5:, :] == -100.0)
    assert output["mel"].shape == mel.shape
    assert torch.isclose(output["loss"], torch.tensor(0.75))


def test_tts_faithful_u3_generate_enforces_cap_before_hf_positional_overrun() -> None:
    class FakeSpeechT5Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(reduction_factor=2)
            self.last_maxlenratio = None
            self.last_minlenratio = None

        def generate(
            self,
            input_ids: torch.Tensor,
            *,
            attention_mask: torch.Tensor,
            speaker_embeddings: torch.Tensor,
            threshold: float,
            minlenratio: float,
            maxlenratio: float,
            return_output_lengths: bool,
        ):
            assert return_output_lengths is True
            self.last_minlenratio = float(minlenratio)
            self.last_maxlenratio = float(maxlenratio)
            decoder_step_cap = math.ceil(7 / self.config.reduction_factor)
            derived_step_cap = int(input_ids.shape[1] * maxlenratio / self.config.reduction_factor)
            if derived_step_cap > decoder_step_cap:
                raise RuntimeError(
                    "The size of tensor a (2561) must match the size of tensor b (2560) at non-singleton dimension 1"
                )
            frames = decoder_step_cap * self.config.reduction_factor
            return (
                torch.zeros(input_ids.shape[0], frames, 80, device=input_ids.device),
                [frames] * input_ids.shape[0],
            )

    fake_model = FakeSpeechT5Model()
    model = TTSSpeechT5FaithfulU3Model.__new__(TTSSpeechT5FaithfulU3Model)
    torch.nn.Module.__init__(model)
    model.speaker_embedding_dim = 8
    model.speaker_embedding_backend = "debug_constant"
    model.stop_threshold = 0.5
    model.minlenratio = 0.0
    model.maxlenratio = 20.0
    model.max_speech_positions = 7
    model.sample_rate_hz = 16000
    model.uses_guided_attention_loss = True
    model.model = fake_model

    output = model.generate(
        text_tokens=torch.tensor([[1, 2, 3, 0, 0]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        speaker_id=torch.tensor([1], dtype=torch.long),
        ref_audio=torch.randn(1, 3200),
        ref_audio_lens=torch.tensor([3200], dtype=torch.long),
    )

    assert fake_model.last_maxlenratio is not None
    assert math.isclose(fake_model.last_maxlenratio, 1.6, rel_tol=0.0, abs_tol=1e-6)
    assert fake_model.last_minlenratio == 0.0
    assert output["mel"].shape == (1, 7, 80)
    assert torch.equal(output["predicted_mel_lens"], torch.tensor([7], dtype=torch.long))


def test_tts_faithful_u3_narrow_train_and_eval_path(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_same_speaker_reference_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_repair_u3.pt"
    artifact_root = tmp_path / "tts_repair_u3_artifacts"
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u3",
        "model=tts_speecht5_faithful_u3",
        "trainer=phasea_tts_repair",
        "experiment=phasea_tts_repair_u3_eval",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=2",
        "data.num_workers=0",
        "data.reference_splits=[train-clean-100]",
        "trainer.max_steps=1",
        "trainer.log_every_n_steps=1",
        "model.hidden_size=64",
        "model.encoder_layers=2",
        "model.decoder_layers=2",
        "model.encoder_attention_heads=4",
        "model.decoder_attention_heads=4",
        "model.encoder_ffn_dim=256",
        "model.decoder_ffn_dim=256",
        "model.speaker_embedding_dim=16",
        "model.max_text_positions=128",
        "model.max_speech_positions=256",
        "model.speaker_embedding_backend=debug_constant",
        "data.max_mel_frames=256",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
        "+data.eval_split=train-clean-100",
        "experiment.eval_batches=1",
        "experiment.tts_eval_profile=fast",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
    )

    train_summary = TTSTask(cfg).run_train(max_steps=1)

    class FakeVocoder:
        def __call__(self, mel: torch.Tensor) -> torch.Tensor:
            return torch.ones(mel.shape[0], max(512, mel.shape[1] * 8))

    transcriptions = iter(
        [
            ["first speaker anchor", "first speaker heldout"],
            ["", ""],
        ]
    )
    monkeypatch.setattr(
        "src.evaluation.tts_metrics._load_speecht5_hifigan_vocoder",
        lambda: FakeVocoder(),
        raising=False,
    )
    monkeypatch.setattr(
        "src.evaluation.tts_metrics.transcribe_waveforms_with_asr_backend",
        lambda waveforms, sample_rate_hz, backend_name: next(transcriptions),
    )

    summary = run_tts_evaluation(cfg)

    assert float(train_summary["completed_steps"]) == 1.0
    assert checkpoint_path.exists()
    assert summary["status"] == "completed"
    assert "teacher_forced_tts_asr_wer" in summary
    assert "free_running_tts_asr_wer" in summary
