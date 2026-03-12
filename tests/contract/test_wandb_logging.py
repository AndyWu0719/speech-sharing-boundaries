from pathlib import Path

from hydra import compose, initialize_config_dir

from src import evaluate, probe, train
from src.utils import wandb_logging


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


class _FakeRun:
    def __init__(self, kwargs: dict[str, object]) -> None:
        self.kwargs = kwargs
        self.summary: dict[str, object] = {}
        self.logged: list[dict[str, object]] = []
        self.finished = False

    def log(self, payload: dict[str, object]) -> None:
        self.logged.append(payload)

    def finish(self) -> None:
        self.finished = True


class _FakeWandb:
    def __init__(self) -> None:
        self.init_calls: list[dict[str, object]] = []
        self.runs: list[_FakeRun] = []

    def init(self, **kwargs: object) -> _FakeRun:
        self.init_calls.append(dict(kwargs))
        run = _FakeRun(dict(kwargs))
        self.runs.append(run)
        return run


def test_log_run_summary_to_wandb_is_noop_when_disabled(monkeypatch) -> None:
    fake_wandb = _FakeWandb()
    monkeypatch.setattr(wandb_logging, "_load_wandb", lambda: fake_wandb)
    cfg = compose_config("logging.mode=disabled")

    wandb_logging.log_run_summary_to_wandb(
        cfg,
        stage="train",
        summary={"task": "asr_only", "last_loss": "1.25"},
    )

    assert fake_wandb.init_calls == []


def test_log_run_summary_to_wandb_uses_online_mode_with_api_key(monkeypatch) -> None:
    fake_wandb = _FakeWandb()
    monkeypatch.setattr(wandb_logging, "_load_wandb", lambda: fake_wandb)
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    cfg = compose_config("logging.mode=online")

    wandb_logging.log_run_summary_to_wandb(
        cfg,
        stage="train",
        summary={
            "task": "unified_factorized",
            "last_loss": "1.25",
            "checkpoint_path": "/tmp/example.pt",
        },
    )

    assert len(fake_wandb.init_calls) == 1
    assert fake_wandb.init_calls[0]["mode"] == "online"
    assert fake_wandb.runs[0].summary["checkpoint_path"] == "/tmp/example.pt"
    assert fake_wandb.runs[0].logged[-1]["last_loss"] == 1.25
    assert fake_wandb.runs[0].finished is True


def test_log_run_summary_to_wandb_falls_back_to_offline_without_api_key(monkeypatch) -> None:
    fake_wandb = _FakeWandb()
    monkeypatch.setattr(wandb_logging, "_load_wandb", lambda: fake_wandb)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    cfg = compose_config("logging.mode=online")

    wandb_logging.log_run_summary_to_wandb(
        cfg,
        stage="evaluate",
        summary={"task": "unified_shared_trunk", "asr_ctc_loss": "2.5"},
    )

    assert len(fake_wandb.init_calls) == 1
    assert fake_wandb.init_calls[0]["mode"] == "offline"
    assert fake_wandb.runs[0].logged[-1]["asr_ctc_loss"] == 2.5


def test_train_run_forwards_final_summary_to_wandb(monkeypatch) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        train,
        "log_run_summary_to_wandb",
        lambda cfg, stage, summary: captured.update({"stage": stage, "summary": dict(summary)}),
    )
    monkeypatch.setattr(train, "run_task_train", lambda cfg: {"last_loss": 1.5, "checkpoint_path": "/tmp/train.pt"})
    cfg = compose_config("task=asr_only", "runtime=single_gpu", "trainer.max_steps=1", "logging.mode=offline")

    output = train.run(cfg)

    assert "last_loss: 1.5" in output
    assert captured["stage"] == "train"
    assert captured["summary"]["checkpoint_path"] == "/tmp/train.pt"


def test_evaluate_run_forwards_final_summary_to_wandb(monkeypatch) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        evaluate,
        "log_run_summary_to_wandb",
        lambda cfg, stage, summary: captured.update({"stage": stage, "summary": dict(summary)}),
    )
    monkeypatch.setattr(
        evaluate,
        "run_unified_evaluation",
        lambda cfg: {"asr_ctc_loss": 2.0, "checkpoint_path": "/tmp/eval.pt"},
    )
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_devclean_libritts_devclean",
        "model=unified_factorized",
        "experiment=unified_stronger_staged",
        "experiment.checkpoint_path=/tmp/eval.pt",
        "runtime=single_gpu",
        "trainer.max_steps=0",
        "logging.mode=offline",
    )

    output = evaluate.run(cfg)

    assert "asr_ctc_loss: 2.0" in output
    assert captured["stage"] == "evaluate"
    assert captured["summary"]["checkpoint_path"] == "/tmp/eval.pt"


def test_probe_run_forwards_final_summary_to_wandb(monkeypatch) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        probe,
        "log_run_summary_to_wandb",
        lambda cfg, stage, summary: captured.update({"stage": stage, "summary": dict(summary)}),
    )
    monkeypatch.setattr(
        probe,
        "run_unified_probe",
        lambda cfg: {"speaker_leakage_gap": 0.05, "checkpoint_path": "/tmp/probe.pt"},
    )
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_devclean_libritts_devclean",
        "model=unified_factorized",
        "experiment=unified_stronger_staged",
        "experiment.checkpoint_path=/tmp/probe.pt",
        "runtime=single_gpu",
        "trainer.max_steps=0",
        "logging.mode=offline",
    )

    output = probe.run(cfg)

    assert "speaker_leakage_gap: 0.05" in output
    assert captured["stage"] == "probe"
    assert captured["summary"]["checkpoint_path"] == "/tmp/probe.pt"
