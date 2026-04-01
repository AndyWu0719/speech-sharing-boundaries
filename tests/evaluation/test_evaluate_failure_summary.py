import json
from pathlib import Path

from omegaconf import OmegaConf
import pytest

from src import evaluate


def test_safe_run_persists_failed_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    summary_path = tmp_path / "summary.json"
    cfg = OmegaConf.create(
        {
            "task": {"name": "factorized_baseline", "family": "unified"},
            "model": {"name": "factorized_baseline"},
            "experiment": {
                "name": "factorized_baseline_460h_200k_eval",
                "checkpoint_path": "/tmp/factorized.pt",
                "eval_summary_path": str(summary_path),
            },
        }
    )

    def _boom(_cfg):
        raise RuntimeError("synthetic eval failure")

    monkeypatch.setattr(evaluate, "run", _boom)

    with pytest.raises(RuntimeError, match="synthetic eval failure"):
        evaluate.safe_run(cfg)

    payload = json.loads(summary_path.read_text())
    assert payload["status"] == "failed"
    assert payload["task"] == "factorized_baseline"
    assert payload["model"] == "factorized_baseline"
    assert payload["experiment"] == "factorized_baseline_460h_200k_eval"
    assert payload["checkpoint_path"] == "/tmp/factorized.pt"
    assert payload["error_type"] == "RuntimeError"
    assert "synthetic eval failure" in payload["error_message"]
