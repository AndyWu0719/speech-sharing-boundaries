from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import torch
from torch import nn
import torchaudio

from src.data.batch_types import ASRBatch
from src.models.baselines import asr_family_controls as control_module
from src.tasks import asr_task as asr_task_module
from src.tasks.asr_task import ASRTask, run_asr_evaluation
from src.models.unified.canonical_utils import build_model_metadata


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _build_tiny_librispeech(root: Path) -> Path:
    sample_rate_hz = 16000
    utterances = [
        ("61-70968-0000", "MISTER QUILTER IS THE APOSTLE"),
        ("61-70968-0001", "WE ARE GLAD TO WELCOME"),
    ]
    speaker_root = root / "train-clean-100" / "61" / "70968"
    speaker_root.mkdir(parents=True, exist_ok=True)
    transcript_lines: list[str] = []
    for index, (utterance_id, text) in enumerate(utterances):
        waveform = torch.sin(torch.linspace(0, 200.0 + 40.0 * index, steps=int(sample_rate_hz * 0.2))).unsqueeze(0)
        torchaudio.save(str(speaker_root / f"{utterance_id}.wav"), waveform, sample_rate_hz)
        transcript_lines.append(f"{utterance_id} {text}")
    (speaker_root / "61-70968.trans.txt").write_text("\n".join(transcript_lines))

    eval_root = root / "dev-clean" / "61" / "70968"
    eval_root.mkdir(parents=True, exist_ok=True)
    (eval_root / "61-70968.trans.txt").write_text("\n".join(transcript_lines))
    for utterance_id, _ in utterances:
        waveform, sr = torchaudio.load(str(speaker_root / f"{utterance_id}.wav"))
        torchaudio.save(str(eval_root / f"{utterance_id}.wav"), waveform, sr)
    return root


class _FakeFamilyModel(nn.Module):
    def __init__(self, *, include_factorized_suffix: bool) -> None:
        super().__init__()
        self.sample_rate_hz = 16000
        self.asr_max_generation_length = 128
        self.asr_processor = SimpleNamespace()
        self.shared_wrapped_encoder = nn.Linear(1, 1)
        self.shared_wrapped_decoder = nn.Linear(1, 1)
        self.asr_model = nn.Module()
        self.asr_model.speecht5 = nn.Module()
        self.asr_model.speecht5.encoder = nn.Module()
        self.asr_model.speecht5.encoder.prenet = nn.Linear(1, 1)
        self.asr_model.speecht5.decoder = nn.Module()
        self.asr_model.speecht5.decoder.prenet = nn.Linear(1, 1)
        self.asr_model.text_decoder_postnet = nn.Linear(1, 1)
        self.tts_model = nn.Module()
        self.tts_model.speecht5 = nn.Module()
        self.tts_model.speecht5.encoder = nn.Module()
        self.tts_model.speecht5.encoder.prenet = nn.Linear(1, 1)
        self.tts_model.speecht5.decoder = nn.Module()
        self.tts_model.speecht5.decoder.prenet = nn.Linear(1, 1)
        self.tts_model.speech_decoder_postnet = nn.Linear(1, 1)
        self.tts_speaker_embedding = nn.Embedding(4, 4)
        self.tts_speaker_embedding_projection = nn.Linear(4, 4)
        self.asr_head = nn.Linear(1, 8)
        if include_factorized_suffix:
            self.tts_private_decoder_suffix = nn.Linear(1, 1)
        self.metadata = build_model_metadata(
            row_name="fake",
            model_name="fake",
            sharing_regime="fake",
            shared_modules=(self.shared_wrapped_encoder, self.shared_wrapped_decoder),
            private_modules=(
                self.asr_model.speecht5.encoder.prenet,
                self.asr_model.speecht5.decoder.prenet,
                self.asr_model.text_decoder_postnet,
            ),
            has_acoustic_latent=False,
        )

    def forward_asr(self, batch) -> dict[str, torch.Tensor]:
        hidden = batch.audio.mean(dim=1, keepdim=True)
        logits = self.asr_head(hidden).unsqueeze(1)
        loss = logits.mean() + self.shared_wrapped_encoder.weight.mean() * 0.0
        return {"loss": loss, "logits": logits}

    def generate_asr(self, batch, *, num_beams: int, max_length: int | None = None):
        del num_beams, max_length
        hypotheses = batch.texts if batch.texts is not None else ["decoded"] * int(batch.audio.shape[0])
        return {
            "predicted_ids": torch.ones(int(batch.audio.shape[0]), 3, dtype=torch.long, device=batch.audio.device),
            "hypotheses": hypotheses,
        }


def test_full_shared_asr_control_freezes_tts_only_parameters(monkeypatch) -> None:
    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_trainclean460_devclean",
        "model=full_shared_asr_control",
        "trainer=phasea_asr_matched_control_100k",
        "experiment=phasea_full_shared_baseline_clean100k_asr_only",
    )

    monkeypatch.setattr(
        control_module,
        "_build_full_shared_asr_family_model",
        lambda **kwargs: _FakeFamilyModel(include_factorized_suffix=False),
    )

    model = ASRTask(cfg).build_model()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert any(name.startswith("family_model.shared_wrapped_encoder") for name in trainable)
    assert any(name.startswith("family_model.asr_model.text_decoder_postnet") for name in trainable)
    assert not any(name.startswith("family_model.tts_model.speecht5.encoder.prenet") for name in trainable)
    assert not any(name.startswith("family_model.tts_speaker_embedding") for name in trainable)


def test_factorized_asr_control_freezes_tts_private_suffix(monkeypatch) -> None:
    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_trainclean460_devclean",
        "model=factorized_asr_control",
        "trainer=phasea_asr_matched_control_100k",
        "experiment=phasea_factorized_baseline_clean100k_asr_only",
    )

    monkeypatch.setattr(
        control_module,
        "_build_factorized_asr_family_model",
        lambda **kwargs: _FakeFamilyModel(include_factorized_suffix=True),
    )

    model = ASRTask(cfg).build_model()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert any(name.startswith("family_model.shared_wrapped_encoder") for name in trainable)
    assert not any(name.startswith("family_model.tts_private_decoder_suffix") for name in trainable)


def test_full_shared_asr_control_one_step_train_and_eval_smoke(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    checkpoint_path = tmp_path / "full_shared_asr_control_step1.pt"
    artifact_root = tmp_path / "full_shared_asr_control_artifacts"

    train_cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_trainclean460_devclean",
        "model=full_shared_asr_control",
        "trainer=phasea_asr_matched_control_100k",
        "experiment=phasea_full_shared_baseline_clean100k_asr_only",
        "data.split=[train-clean-100]",
        "data.batch_size=1",
        "data.eval_batch_size=1",
        "data.num_workers=0",
        f"data.dataset_root={corpus_root}",
        f"data.eval_dataset_root={corpus_root}",
        f"experiment.checkpoint_path={checkpoint_path}",
    )

    monkeypatch.setattr(
        control_module,
        "_build_full_shared_asr_family_model",
        lambda **kwargs: _FakeFamilyModel(include_factorized_suffix=False),
    )

    task = ASRTask(train_cfg)
    train_summary = task.run_train(max_steps=1)

    eval_cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_trainclean460_devclean",
        "model=full_shared_asr_control",
        "trainer=phasea_asr_matched_control_100k",
        "experiment=phasea_full_shared_baseline_clean100k_asr_only_eval",
        "data.split=[train-clean-100]",
        "data.batch_size=1",
        "data.eval_batch_size=1",
        "data.num_workers=0",
        f"data.dataset_root={corpus_root}",
        f"data.eval_dataset_root={corpus_root}",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
        "experiment.eval_batches=1",
    )

    eval_summary = run_asr_evaluation(eval_cfg)

    assert train_summary["completed_steps"] == 1.0
    assert checkpoint_path.exists()
    assert eval_summary["status"] == "completed"
    assert eval_summary["asr_eval_batches"] == 1.0
    assert eval_summary["asr_greedy_non_empty_rate"] == 1.0
    assert Path(eval_summary["asr_decode_sample_path"]).exists()


class _TinyTrainOnlyModel(nn.Module):
    uses_native_train_loss = True

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, *, audio: torch.Tensor, audio_lens: torch.Tensor, texts: list[str] | None) -> dict[str, torch.Tensor]:
        del audio, audio_lens, texts
        return {"loss": self.weight.square().mean()}


def _tiny_asr_batch() -> ASRBatch:
    return ASRBatch(
        audio=torch.ones(1, 8),
        audio_lens=torch.tensor([8], dtype=torch.long),
        text_tokens=torch.ones(1, 4, dtype=torch.long),
        text_lens=torch.tensor([4], dtype=torch.long),
        texts=["HELLO WORLD"],
    )


def test_asr_task_rebuilds_train_dataloader_between_epochs(monkeypatch) -> None:
    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_trainclean460_devclean",
        "model=full_shared_asr_control",
        "trainer=phasea_asr_matched_control_100k",
        "experiment=phasea_full_shared_baseline_clean100k_asr_only",
        "trainer.log_every_n_steps=1000",
    )

    task = ASRTask(cfg)
    dataloader_build_count = 0

    def fake_build_model():
        return _TinyTrainOnlyModel()

    def fake_build_dataloader():
        nonlocal dataloader_build_count
        dataloader_build_count += 1
        return [_tiny_asr_batch(), _tiny_asr_batch()]

    monkeypatch.setattr(asr_task_module, "_resolve_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(task, "build_model", fake_build_model)
    monkeypatch.setattr(task, "build_dataloader", fake_build_dataloader)

    train_summary = task.run_train(max_steps=5)

    assert train_summary["completed_steps"] == 5.0
    assert dataloader_build_count >= 3
