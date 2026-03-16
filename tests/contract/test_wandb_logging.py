from pathlib import Path
import warnings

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


class _RaisingSummary(dict[str, object]):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def update(self, *args, **kwargs) -> None:  # type: ignore[override]
        raise self.error


class _FailingWandb(_FakeWandb):
    def __init__(self, *, fail_on: str, fail_first_n: int = 1) -> None:
        super().__init__()
        self.fail_on = fail_on
        self.remaining_failures = fail_first_n

    def init(self, **kwargs: object) -> _FakeRun:
        self.init_calls.append(dict(kwargs))
        if self.fail_on == "init" and self.remaining_failures > 0:
            self.remaining_failures -= 1
            raise RuntimeError("wandb init timed out")

        run = _FakeRun(dict(kwargs))
        if self.remaining_failures > 0 and self.fail_on == "summary_update":
            self.remaining_failures -= 1
            run.summary = _RaisingSummary(RuntimeError("wandb summary update timed out"))
        elif self.remaining_failures > 0 and self.fail_on == "finish":
            self.remaining_failures -= 1

            def _raise_finish() -> None:
                raise RuntimeError("wandb finish timed out")

            run.finish = _raise_finish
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


def test_log_run_summary_to_wandb_preserves_canonical_metadata_when_present(monkeypatch) -> None:
    fake_wandb = _FakeWandb()
    monkeypatch.setattr(wandb_logging, "_load_wandb", lambda: fake_wandb)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    cfg = compose_config(
        "task=unified_factorized_content_only",
        "model=unified_factorized_content_only_300m",
        "logging.mode=online",
    )

    wandb_logging.log_run_summary_to_wandb(
        cfg,
        stage="train",
        summary={
            "task": "unified_factorized_content_only",
            "canonical_row_name": "unified_factorized_content_only",
            "canonical_sharing_regime": "factorized_content_only",
            "canonical_total_parameter_count": "292584641",
            "canonical_shared_parameter_count": "163760128",
            "canonical_private_parameter_count": "128824513",
            "canonical_has_za": "true",
        },
    )

    assert fake_wandb.runs[0].summary["canonical_row_name"] == "unified_factorized_content_only"
    assert fake_wandb.runs[0].summary["canonical_sharing_regime"] == "factorized_content_only"
    assert fake_wandb.runs[0].logged[-1]["canonical_total_parameter_count"] == 292584641
    assert fake_wandb.runs[0].logged[-1]["canonical_shared_parameter_count"] == 163760128
    assert fake_wandb.runs[0].logged[-1]["canonical_private_parameter_count"] == 128824513
    assert fake_wandb.runs[0].logged[-1]["canonical_has_za"] is True


def test_log_run_summary_to_wandb_best_effort_retries_offline_after_late_online_failure(monkeypatch) -> None:
    failing_wandb = _FailingWandb(fail_on="summary_update")
    monkeypatch.setattr(wandb_logging, "_load_wandb", lambda: failing_wandb)
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    cfg = compose_config("logging.mode=online")

    with warnings.catch_warnings(record=True) as caught:
        status = wandb_logging.log_run_summary_to_wandb_best_effort(
            cfg,
            stage="evaluate",
            summary={"task": "tts_only", "tts_mel_l1": "0.5"},
        )

    assert status == "offline_fallback"
    assert [call["mode"] for call in failing_wandb.init_calls] == ["online", "offline"]
    assert failing_wandb.runs[-1].logged[-1]["tts_mel_l1"] == 0.5
    assert any("falling back to offline" in str(warning.message) for warning in caught)


def test_evaluate_run_keeps_local_summary_when_wandb_logging_fails(monkeypatch) -> None:
    failing_wandb = _FailingWandb(fail_on="init", fail_first_n=2)
    monkeypatch.setattr(wandb_logging, "_load_wandb", lambda: failing_wandb)
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.setattr(
        evaluate,
        "run_unified_evaluation",
        lambda cfg: {"asr_ctc_loss": 2.0, "checkpoint_path": "/tmp/eval.pt", "tts_artifact_root": "/tmp/artifacts"},
    )
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_devclean_libritts_devclean",
        "model=unified_factorized",
        "experiment=unified_stronger_staged",
        "experiment.checkpoint_path=/tmp/eval.pt",
        "runtime=single_gpu",
        "trainer.max_steps=0",
        "logging.mode=online",
    )

    with warnings.catch_warnings(record=True) as caught:
        output = evaluate.run(cfg)

    assert "asr_ctc_loss: 2.0" in output
    assert "tts_artifact_root: /tmp/artifacts" in output
    assert len(failing_wandb.init_calls) == 2
    assert any("W&B logging failed" in str(warning.message) for warning in caught)


def test_probe_run_keeps_local_summary_when_wandb_logging_fails(monkeypatch) -> None:
    failing_wandb = _FailingWandb(fail_on="finish", fail_first_n=2)
    monkeypatch.setattr(wandb_logging, "_load_wandb", lambda: failing_wandb)
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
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
        "logging.mode=online",
    )

    with warnings.catch_warnings(record=True) as caught:
        output = probe.run(cfg)

    assert "speaker_leakage_gap: 0.05" in output
    assert len(failing_wandb.init_calls) == 2
    assert any("W&B logging failed" in str(warning.message) for warning in caught)


def test_train_run_forwards_canonical_metadata_to_wandb(monkeypatch) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        train,
        "log_run_summary_to_wandb",
        lambda cfg, stage, summary: captured.update({"stage": stage, "summary": dict(summary)}),
    )
    monkeypatch.setattr(
        train,
        "run_task_train",
        lambda cfg: {
            "last_loss": 1.5,
            "canonical_row_name": "unified_factorized_content_only",
            "canonical_sharing_regime": "factorized_content_only",
            "canonical_total_parameter_count": 292584641,
            "canonical_shared_parameter_count": 163760128,
            "canonical_private_parameter_count": 128824513,
            "canonical_has_za": True,
        },
    )
    cfg = compose_config(
        "task=unified_factorized_content_only",
        "model=unified_factorized_content_only_300m",
        "runtime=single_gpu",
        "trainer.max_steps=0",
        "logging.mode=offline",
    )

    output = train.run(cfg)

    assert "canonical_row_name: unified_factorized_content_only" in output
    assert captured["stage"] == "train"
    assert captured["summary"]["canonical_row_name"] == "unified_factorized_content_only"
    assert captured["summary"]["canonical_sharing_regime"] == "factorized_content_only"
    assert captured["summary"]["canonical_total_parameter_count"] == "292584641"
    assert captured["summary"]["canonical_shared_parameter_count"] == "163760128"
    assert captured["summary"]["canonical_private_parameter_count"] == "128824513"
    assert captured["summary"]["canonical_has_za"] == "True"


def test_train_run_forwards_final_summary_to_wandb(monkeypatch) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        train,
        "log_run_summary_to_wandb",
        lambda cfg, stage, summary: captured.update({"stage": stage, "summary": dict(summary)}),
    )
    monkeypatch.setattr(train, "run_task_train", lambda cfg: {"last_loss": 1.5, "checkpoint_path": "/tmp/train.pt"})
    cfg = compose_config(
        "task=asr_only",
        "model=asr_ctc",
        "runtime=single_gpu",
        "trainer.max_steps=1",
        "logging.mode=offline",
    )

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
