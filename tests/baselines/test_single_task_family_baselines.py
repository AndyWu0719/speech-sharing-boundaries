from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import torch
from torch import nn

from src.data.batch_types import ASRBatch
from src.data.collators import ASRBatchMetadata, ASRCollatorOutput
from src.evaluate import run as run_evaluate_entrypoint
from src.tasks.asr_task import ASRTask, run_asr_evaluation
from src.tasks.tts_task import TTSTask


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


class _FakeASRProcessor:
    def __call__(self, *args, **kwargs):
        if "text_target" in kwargs:
            return {
                "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            }
        return {
            "input_values": torch.zeros(1, 8),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
        }

    def batch_decode(self, predicted_ids, skip_special_tokens=True):
        del predicted_ids, skip_special_tokens
        return ["HELLO"]


class _FakeTTSProcessor:
    def __call__(self, *args, **kwargs):
        del args
        return {
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        }


class _FakeASRRouteModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.speecht5 = nn.Module()
        self.speecht5.encoder = nn.Module()
        self.speecht5.encoder.prenet = nn.Linear(1, 1)
        self.speecht5.decoder = nn.Module()
        self.speecht5.decoder.prenet = nn.Linear(1, 1)
        self.text_decoder_postnet = nn.Linear(1, 1)

    def forward(self, *args, **kwargs):
        del args, kwargs
        return SimpleNamespace(loss=torch.tensor(1.0), logits=torch.zeros(1, 2, 4))

    def generate(self, *args, **kwargs):
        del args, kwargs
        return torch.ones(1, 3, dtype=torch.long)


class _FakeTTSConfig:
    speaker_embedding_dim = 512
    reduction_factor = 2


class _FakeTTSRouteModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = _FakeTTSConfig()
        self.speecht5 = nn.Module()
        self.speecht5.encoder = nn.Module()
        self.speecht5.encoder.prenet = nn.Linear(1, 1)
        self.speecht5.decoder = nn.Module()
        self.speecht5.decoder.prenet = nn.Linear(1, 1)
        self.speech_decoder_postnet = nn.Linear(1, 1)

    def forward(self, *args, **kwargs):
        del args, kwargs
        return SimpleNamespace(spectrogram=torch.zeros(1, 4, 80), loss=torch.tensor(1.0))

    def generate(self, *args, **kwargs):
        del args, kwargs
        return torch.zeros(1, 4, 80), [4]


class _FakeUnifiedFamilyModel(nn.Module):
    def __init__(self, *, include_factorized_parts: bool) -> None:
        super().__init__()
        self.sample_rate_hz = 16000
        self.asr_max_generation_length = 128
        self.tts_stop_threshold = 0.5
        self.tts_minlenratio = 0.0
        self.tts_maxlenratio = 20.0
        self.tts_max_speech_positions = 2560
        self.speaker_embedding_backend = "wavlm_base_plus_sv"
        self.asr_processor = _FakeASRProcessor()
        self.tts_processor = _FakeTTSProcessor()
        self.asr_model = _FakeASRRouteModel()
        self.tts_model = _FakeTTSRouteModel()
        self.shared_wrapped_encoder = nn.Linear(1, 1)
        self.shared_wrapped_decoder = nn.Linear(1, 1)
        self.shared_decoder_prefix = nn.ModuleList([nn.Linear(1, 1)])
        self.asr_private_decoder_suffix = nn.ModuleList([nn.Linear(1, 1)])
        self.tts_private_decoder_suffix = nn.ModuleList([nn.Linear(1, 1)])
        self.metadata = SimpleNamespace(
            row_name="fake",
            model_name="fake",
            sharing_regime="fake",
        )
        if not include_factorized_parts:
            del self.shared_decoder_prefix
            del self.asr_private_decoder_suffix
            del self.tts_private_decoder_suffix


def test_new_single_task_family_surfaces_compose() -> None:
    cases = [
        ("task=asr_only", "model=full_shared_asr_family_baseline", "experiment=phasea_full_shared_asr_family_baseline_clean100k"),
        ("task=asr_only", "model=factorized_asr_family_baseline", "experiment=phasea_factorized_asr_family_baseline_clean100k"),
        ("task=tts_only", "model=full_shared_tts_family_baseline", "experiment=phasea_full_shared_tts_family_baseline_clean100k"),
        ("task=tts_only", "model=factorized_tts_family_baseline", "experiment=phasea_factorized_tts_family_baseline_clean100k"),
    ]
    for task_override, model_override, experiment_override in cases:
        cfg = compose_config(task_override, model_override, experiment_override)
        assert str(cfg.task.name) in {"asr_only", "tts_only"}
        assert "family_baseline" in str(cfg.model.name)
        assert "family_baseline" in str(cfg.experiment.name)


def test_full_shared_asr_family_baseline_builds_without_tts_branch(monkeypatch) -> None:
    from src.models.baselines import asr_family_baselines as module

    monkeypatch.setattr(
        module,
        "_build_full_shared_family_model",
        lambda **kwargs: _FakeUnifiedFamilyModel(include_factorized_parts=False),
    )

    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_trainclean460_devclean",
        "model=full_shared_asr_family_baseline",
        "trainer=phasea_asr_family_baseline_100k",
        "experiment=phasea_full_shared_asr_family_baseline_clean100k",
    )
    model = ASRTask(cfg).build_model()
    parameter_names = {name for name, _ in model.named_parameters()}
    assert any(name.startswith("asr_model.") for name in parameter_names)
    assert not any(name.startswith("tts_model.") for name in parameter_names)


def test_factorized_tts_family_baseline_builds_without_asr_branch(monkeypatch) -> None:
    from src.models.baselines import tts_family_baselines as module

    monkeypatch.setattr(
        module,
        "_build_factorized_family_model",
        lambda **kwargs: _FakeUnifiedFamilyModel(include_factorized_parts=True),
    )

    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_trainclean460_devclean",
        "model=factorized_tts_family_baseline",
        "trainer=phasea_tts_family_baseline_100k",
        "experiment=phasea_factorized_tts_family_baseline_clean100k",
    )
    model = TTSTask(cfg).build_model()
    parameter_names = {name for name, _ in model.named_parameters()}
    assert any(name.startswith("tts_model.") for name in parameter_names)
    assert not any(name.startswith("asr_model.") for name in parameter_names)


def test_tts_family_baseline_eval_dry_run_does_not_require_checkpoint_file() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_trainclean460_devclean",
        "model=full_shared_tts_family_baseline",
        "trainer=phasea_tts_family_baseline_100k",
        "experiment=phasea_full_shared_tts_family_baseline_clean100k_eval",
        "experiment.dry_run=true",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "experiment.checkpoint_path=/tmp/does_not_exist_tts_family_baseline.pt",
    )
    summary = run_evaluate_entrypoint(cfg)
    assert "status: dry_run" in summary


def test_tts_task_preserves_list_splits_for_family_baselines(monkeypatch) -> None:
    import src.tasks.tts_task as tts_task_module

    captured: dict[str, object] = {}

    class _CaptureDataset:
        def __init__(self, *args, **kwargs) -> None:
            del args
            captured["split"] = kwargs["split"]

    monkeypatch.setattr(tts_task_module, "LibriTTSDataset", _CaptureDataset)

    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_trainclean460_devclean",
        "model=full_shared_tts_family_baseline",
        "trainer=phasea_tts_family_baseline_100k",
        "experiment=phasea_full_shared_tts_family_baseline_clean100k",
    )
    TTSTask(cfg).build_dataset()

    assert captured["split"] == ["train-clean-100", "train-clean-360"]


def test_tts_task_eval_dataloader_uses_eval_batch_size_and_eval_num_workers(monkeypatch) -> None:
    import src.tasks.tts_task as tts_task_module

    captured: dict[str, object] = {}

    class _CaptureDataset:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

    class _CaptureDataLoader:
        def __init__(self, dataset, **kwargs) -> None:
            captured["dataset"] = dataset
            captured.update(kwargs)

    monkeypatch.setattr(tts_task_module, "LibriTTSDataset", _CaptureDataset)
    monkeypatch.setattr(tts_task_module, "DataLoader", _CaptureDataLoader)

    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_trainclean460_devclean",
        "model=full_shared_tts_family_baseline",
        "trainer=phasea_tts_family_baseline_100k",
        "experiment=phasea_full_shared_tts_family_baseline_clean100k_eval",
        "data.eval_batch_size=3",
        "data.eval_num_workers=0",
    )
    TTSTask(cfg).build_eval_dataloader()

    assert captured["batch_size"] == 3
    assert captured["num_workers"] == 0
    assert captured["shuffle"] is False


def test_asr_family_eval_writes_summary_when_eval_summary_path_is_configured(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import json
    from types import SimpleNamespace

    import src.tasks.asr_task as asr_task_module

    class _FakeEvalModel(nn.Module):
        uses_generate_transcription = True

        def eval(self):
            return self

        def forward(self, *args, **kwargs):
            del args, kwargs
            return {"loss": torch.tensor(0.25)}

        def generate(self, *args, **kwargs):
            num_beams = kwargs["num_beams"]
            hypothesis = "HELLO" if num_beams == 1 else "HELLO"
            return {"hypotheses": [hypothesis]}

    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_trainclean460_devclean",
        "model=full_shared_asr_family_baseline",
        "trainer=phasea_asr_family_baseline_100k",
        "experiment=phasea_full_shared_asr_family_baseline_clean100k_eval",
        f"experiment.checkpoint_path={tmp_path / 'asr_eval.pt'}",
        f"+experiment.eval_summary_path={tmp_path / 'summary.json'}",
        "+experiment.eval_progress_every_n_batches=1",
        "experiment.eval_batches=1",
        f"experiment.artifact_root={tmp_path / 'artifacts'}",
    )

    collated = ASRCollatorOutput(
        batch=ASRBatch(
            audio=torch.zeros(1, 8),
            audio_lens=torch.tensor([8], dtype=torch.long),
            text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
            text_lens=torch.tensor([3], dtype=torch.long),
            texts=["HELLO"],
        ),
        metadata=ASRBatchMetadata(
            speaker_id=torch.tensor([0], dtype=torch.long),
            utterance_id=["utt0"],
        ),
    )

    fake_task = SimpleNamespace(build_eval_dataloader=lambda: [collated])

    monkeypatch.setattr(
        asr_task_module,
        "load_asr_checkpoint",
        lambda cfg, device=None: (fake_task, _FakeEvalModel(), {"completed_steps": 10}),
    )

    summary = run_asr_evaluation(cfg)

    summary_path = tmp_path / "summary.json"
    assert summary["status"] == "completed"
    assert summary_path.exists()
    persisted = json.loads(summary_path.read_text(encoding="utf-8"))
    assert persisted["status"] == "completed"
    assert persisted["asr_wer"] == 0.0
