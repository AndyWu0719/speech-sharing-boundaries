import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_mock_torchrun(tmp_path: Path) -> Path:
    mock_path = tmp_path / "torchrun"
    mock_path.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            printf 'cuda=%s\\n' "${CUDA_VISIBLE_DEVICES:-}"
            printf 'argv=%s\\n' "$*"
            """
        )
    )
    mock_path.chmod(0o755)
    return mock_path


def _write_mock_cp(tmp_path: Path) -> Path:
    mock_path = tmp_path / "cp"
    mock_path.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            dest="${@: -1}"
            mkdir -p "$(dirname "${dest}")"
            : > "${dest}"
            printf 'cp=%s\\n' "$*"
            """
        )
    )
    mock_path.chmod(0o755)
    return mock_path


def _write_mock_conda(tmp_path: Path) -> Path:
    mock_path = tmp_path / "conda"
    mock_path.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            printf 'conda=%s\\n' "$*"
            if [[ "${1:-}" == "run" ]]; then
              shift
              if [[ "${1:-}" == "--live-stream" ]]; then
                shift
              fi
              if [[ "${1:-}" == "-n" ]]; then
                shift 2
              fi
            fi
            exec "$@"
            """
        )
    )
    mock_path.chmod(0o755)
    return mock_path


def _write_mock_python(tmp_path: Path) -> Path:
    mock_path = tmp_path / "python"
    mock_path.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            printf 'python=%s\\n' "$*"
            """
        )
    )
    mock_path.chmod(0o755)
    return mock_path


def _write_mock_sleep(tmp_path: Path) -> Path:
    mock_path = tmp_path / "sleep"
    mock_path.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            exit 0
            """
        )
    )
    mock_path.chmod(0o755)
    return mock_path


@pytest.mark.parametrize(
    ("script_name", "expected_module"),
    [
        ("launch_train.sh", "src.train"),
        ("launch_eval.sh", "src.evaluate"),
        ("run_probes.sh", "src.probe"),
    ],
)
def test_launch_scripts_use_torchrun_defaults_via_shared_path(
    tmp_path: Path,
    script_name: str,
    expected_module: str,
) -> None:
    _write_mock_torchrun(tmp_path)
    env = dict(os.environ)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / script_name), "trainer.max_steps=0"],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "cuda=2,3" in result.stdout
    assert "--standalone" in result.stdout
    assert "--nproc_per_node=2" in result.stdout
    assert f"-m {expected_module}" in result.stdout


def test_ablation_launcher_reuses_training_launch_policy(tmp_path: Path) -> None:
    _write_mock_torchrun(tmp_path)
    _write_mock_cp(tmp_path)
    env = dict(os.environ)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_phasea_u0_reset.sh"), "logging.mode=disabled"],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("-m src.train") == 5
    assert result.stdout.count("-m src.evaluate") == 5
    assert result.stdout.count("--nproc_per_node=2") == 5
    assert result.stdout.count("--nproc_per_node=1") == 5
    assert "trainer=phasea_asr" in result.stdout
    assert "trainer=phasea_tts" in result.stdout
    assert "trainer=phasea_unified" in result.stdout
    assert "experiment=phasea_asr_baseline" in result.stdout
    assert "experiment=phasea_tts_baseline" in result.stdout
    assert "experiment=phasea_unified_shared_trunk" in result.stdout
    assert "data=librispeech_phasea_clean100_devclean" in result.stdout
    assert "data=libritts_phasea_clean100_holdout" in result.stdout
    assert "data=unified_phasea_clean100_holdout" in result.stdout
    assert "task=unified_shared_trunk" in result.stdout
    assert "task=unified_factorized" not in result.stdout
    assert "task=unified_full_share" not in result.stdout


def test_exploratory_launchers_are_archived_out_of_active_scripts_surface() -> None:
    assert not (REPO_ROOT / "scripts" / "run_ablation_suite.sh").exists()
    assert not (REPO_ROOT / "scripts" / "run_stronger_validation_batch.sh").exists()
    assert not (REPO_ROOT / "scripts" / "run_phase2b_recipe_revision_batch.sh").exists()
    assert (REPO_ROOT / "scripts" / "exploratory" / "run_ablation_suite.sh").exists()
    assert (REPO_ROOT / "scripts" / "exploratory" / "run_stronger_validation_batch.sh").exists()
    assert (REPO_ROOT / "scripts" / "exploratory" / "run_phase2b_recipe_revision_batch.sh").exists()


def test_phasea_orchestrator_uses_single_gpu_runtime_for_single_task_jobs(tmp_path: Path) -> None:
    _write_mock_conda(tmp_path)
    _write_mock_torchrun(tmp_path)
    _write_mock_python(tmp_path)
    _write_mock_cp(tmp_path)
    _write_mock_sleep(tmp_path)
    env = dict(os.environ)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"
    env["OUTPUT_ROOT"] = str(tmp_path / "phasea")
    env["USE_CONDA_RUN"] = "1"

    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "launch_phasea_u0_orchestrator.sh")],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    asr_log = (tmp_path / "phasea" / "logs" / "asr_only.log").read_text()
    tts_log = (tmp_path / "phasea" / "logs" / "tts_only.log").read_text()
    unified_log = (tmp_path / "phasea" / "logs" / "unified_shared_trunk.log").read_text()

    assert "python=-m src.train task=asr_only" in asr_log
    assert "python=-m src.train task=tts_only" in tts_log
    assert "task=unified_shared_trunk" in unified_log
    assert "conda=run --live-stream -n" in asr_log
    assert "conda=run --live-stream -n" in tts_log
    assert "conda=run --live-stream -n" in unified_log
    assert "runtime=single_gpu" in asr_log
    assert "runtime=single_gpu" in tts_log
    assert "runtime.cuda_visible_devices=2" in asr_log
    assert "runtime.cuda_visible_devices=3" in tts_log
