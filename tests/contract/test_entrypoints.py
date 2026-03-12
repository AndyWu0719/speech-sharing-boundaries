import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("module_name", "task_name"),
    [
        ("src.train", "asr_only"),
        ("src.evaluate", "tts_only"),
        ("src.probe", "unified_factorized"),
    ],
)
def test_entrypoints_support_dry_run(module_name: str, task_name: str) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            module_name,
            f"task={task_name}",
            "trainer.max_steps=0",
            "logging.mode=disabled",
            "runtime=single_gpu",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "status: dry_run" in result.stdout
    assert f"task: {task_name}" in result.stdout


def test_train_direct_python_rejects_default_multi_process_runtime_contract() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=asr_only",
            "trainer.max_steps=0",
            "logging.mode=disabled",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "requires torchrun when runtime.nproc_per_node > 1" in result.stderr
