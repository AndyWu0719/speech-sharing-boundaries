import os
import subprocess
import sys
import textwrap
import time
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
            if [[ -n "${TRACE_FILE:-}" ]]; then
              printf 'torchrun %s\\n' "$*" >> "${TRACE_FILE}"
            fi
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
            if [[ -n "${TRACE_FILE:-}" ]]; then
              printf 'python %s\\n' "$*" >> "${TRACE_FILE}"
            fi
            if [[ "${BLOCK_ANCHOR_TRAINS:-0}" == "1" ]] && [[ "$*" == *"-m src.train"* ]] && ([[ "$*" == *"task=asr_only"* ]] || [[ "$*" == *"task=tts_only"* ]]); then
              while [[ ! -f "${BLOCK_ANCHOR_RELEASE_FILE}" ]]; do
                /bin/sleep 0.01
              done
            fi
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


def _phasea_orchestrator_env(tmp_path: Path) -> dict[str, str]:
    _write_mock_conda(tmp_path)
    _write_mock_torchrun(tmp_path)
    _write_mock_python(tmp_path)
    _write_mock_cp(tmp_path)
    _write_mock_sleep(tmp_path)
    env = dict(os.environ)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"
    env["OUTPUT_ROOT"] = str(tmp_path / "phasea")
    env["USE_CONDA_RUN"] = "1"
    env.pop("CONDA_ENV_NAME", None)
    env["TRACE_FILE"] = str(tmp_path / "trace.log")
    env["BLOCK_ANCHOR_RELEASE_FILE"] = str(tmp_path / "release-anchors")
    env["ASR_TRAIN_ROOT"] = str(tmp_path / "mock_librispeech_train")
    env["ASR_EVAL_ROOT"] = str(tmp_path / "mock_librispeech_dev")
    env["TTS_ROOT"] = str(tmp_path / "mock_libritts_train")
    manifest_path = tmp_path / "holdout.tsv"
    manifest_path.write_text("utterance_id\tspeaker_id\tchapter_id\tsource_split\tdest_split\n")
    env["TTS_HOLDOUT_MANIFEST"] = str(manifest_path)
    return env


def _wait_for_trace_lines(trace_path: Path, expected_fragments: tuple[str, ...], timeout_s: float = 5.0) -> list[str]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if trace_path.exists():
            trace_lines = trace_path.read_text().splitlines()
            if all(any(fragment in line for line in trace_lines) for fragment in expected_fragments):
                return trace_lines
        time.sleep(0.01)
    pytest.fail(f"Timed out waiting for trace fragments {expected_fragments} in {trace_path}")


def _trace_index(trace_lines: list[str], fragment: str) -> int:
    for index, line in enumerate(trace_lines):
        if fragment in line:
            return index
    raise AssertionError(f"Trace fragment not found: {fragment}")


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


def test_legacy_launchers_are_archived_out_of_active_scripts_surface() -> None:
    assert not (REPO_ROOT / "scripts" / "run_ablation_suite.sh").exists()
    assert not (REPO_ROOT / "scripts" / "run_stronger_validation_batch.sh").exists()
    assert not (REPO_ROOT / "scripts" / "run_phase2b_recipe_revision_batch.sh").exists()
    assert (REPO_ROOT / "scripts" / "legacy" / "run_ablation_suite.sh").exists()
    assert (REPO_ROOT / "scripts" / "legacy" / "run_stronger_validation_batch.sh").exists()
    assert (REPO_ROOT / "scripts" / "legacy" / "run_phase2b_recipe_revision_batch.sh").exists()


def test_phasea_orchestrator_uses_single_gpu_runtime_for_single_task_jobs(tmp_path: Path) -> None:
    env = _phasea_orchestrator_env(tmp_path)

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
    assert "conda=run --live-stream -n unified-asr-tts" in asr_log
    assert "conda=run --live-stream -n unified-asr-tts" in tts_log
    assert "conda=run --live-stream -n unified-asr-tts" in unified_log
    assert "runtime=single_gpu" in asr_log
    assert "runtime=single_gpu" in tts_log
    assert "runtime.cuda_visible_devices=2" in asr_log
    assert "runtime.cuda_visible_devices=3" in tts_log


def test_phasea_orchestrator_default_mode_keeps_concurrent_anchor_launches_before_unified(tmp_path: Path) -> None:
    env = _phasea_orchestrator_env(tmp_path)
    env["BLOCK_ANCHOR_TRAINS"] = "1"

    process = subprocess.Popen(
        ["bash", str(REPO_ROOT / "scripts" / "launch_phasea_u0_orchestrator.sh")],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    trace_path = tmp_path / "trace.log"
    trace_lines = _wait_for_trace_lines(
        trace_path,
        ("python -m src.train task=asr_only", "python -m src.train task=tts_only"),
    )
    assert not any("task=unified_shared_trunk" in line for line in trace_lines)
    assert not any("-m src.evaluate task=asr_only" in line for line in trace_lines)
    assert not any("-m src.evaluate task=tts_only" in line for line in trace_lines)

    Path(env["BLOCK_ANCHOR_RELEASE_FILE"]).write_text("release\n")
    stdout, stderr = process.communicate(timeout=5)
    assert process.returncode == 0, stderr

    asr_log = (tmp_path / "phasea" / "logs" / "asr_only.log").read_text()
    tts_log = (tmp_path / "phasea" / "logs" / "tts_only.log").read_text()
    unified_log = (tmp_path / "phasea" / "logs" / "unified_shared_trunk.log").read_text()
    trace_lines = trace_path.read_text().splitlines()

    assert _trace_index(trace_lines, "task=unified_shared_trunk") > _trace_index(
        trace_lines,
        "python -m src.evaluate task=asr_only",
    )
    assert _trace_index(trace_lines, "task=unified_shared_trunk") > _trace_index(
        trace_lines,
        "python -m src.evaluate task=tts_only",
    )

    assert f"data.dataset_root={env['ASR_TRAIN_ROOT']}" in asr_log
    assert f"data.eval_dataset_root={env['ASR_EVAL_ROOT']}" in asr_log
    assert "trainer=phasea_asr" in asr_log
    assert "experiment.checkpoint_path=" in asr_log
    assert "asr_only_step80000.pt" in asr_log

    assert f"data.dataset_root={env['TTS_ROOT']}" in tts_log
    assert "data=libritts_phasea_clean100_holdout" in tts_log
    assert f"data.holdout_manifest={env['TTS_HOLDOUT_MANIFEST']}" in tts_log
    assert "trainer=phasea_tts" in tts_log
    assert "tts_only_step100000.pt" in tts_log

    assert f"data.asr.dataset_root={env['ASR_TRAIN_ROOT']}" in unified_log
    assert f"data.asr.eval_dataset_root={env['ASR_EVAL_ROOT']}" in unified_log
    assert f"data.tts.dataset_root={env['TTS_ROOT']}" in unified_log
    assert f"data.tts.holdout_manifest={env['TTS_HOLDOUT_MANIFEST']}" in unified_log
    assert "data=unified_phasea_clean100_holdout" in unified_log
    assert "trainer=phasea_unified" in unified_log
    assert stdout == ""


def test_phasea_orchestrator_gate_mode_keeps_concurrent_bounded_anchors_before_unified(tmp_path: Path) -> None:
    env = _phasea_orchestrator_env(tmp_path)
    env["PHASEA_U0_MODE"] = "gate"
    env["ASR_GATE_STEPS"] = "20000"
    env["TTS_GATE_STEPS"] = "30000"
    env["BLOCK_ANCHOR_TRAINS"] = "1"

    process = subprocess.Popen(
        ["bash", str(REPO_ROOT / "scripts" / "launch_phasea_u0_orchestrator.sh")],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    trace_path = tmp_path / "trace.log"
    trace_lines = _wait_for_trace_lines(
        trace_path,
        ("python -m src.train task=asr_only", "python -m src.train task=tts_only"),
    )
    assert not any("task=unified_shared_trunk" in line for line in trace_lines)
    assert not any("-m src.evaluate task=asr_only" in line for line in trace_lines)
    assert not any("-m src.evaluate task=tts_only" in line for line in trace_lines)

    Path(env["BLOCK_ANCHOR_RELEASE_FILE"]).write_text("release\n")
    stdout, stderr = process.communicate(timeout=5)
    assert process.returncode == 0, stderr

    asr_log = (tmp_path / "phasea" / "logs" / "asr_only.log").read_text()
    tts_log = (tmp_path / "phasea" / "logs" / "tts_only.log").read_text()
    unified_log = (tmp_path / "phasea" / "logs" / "unified_shared_trunk.log").read_text()
    trace_lines = trace_path.read_text().splitlines()

    assert _trace_index(trace_lines, "task=unified_shared_trunk") > _trace_index(
        trace_lines,
        "python -m src.train task=asr_only",
    )
    assert _trace_index(trace_lines, "task=unified_shared_trunk") > _trace_index(
        trace_lines,
        "python -m src.train task=tts_only",
    )
    assert not any("-m src.evaluate task=asr_only" in line for line in trace_lines)
    assert not any("-m src.evaluate task=tts_only" in line for line in trace_lines)

    assert "trainer.max_steps=20000" in asr_log
    assert "asr_only_gate_step20000.pt" in asr_log
    assert f"data.dataset_root={env['ASR_TRAIN_ROOT']}" in asr_log
    assert f"data.eval_dataset_root={env['ASR_EVAL_ROOT']}" in asr_log

    assert "trainer.max_steps=30000" in tts_log
    assert "tts_only_gate_step30000.pt" in tts_log
    assert f"data.dataset_root={env['TTS_ROOT']}" in tts_log
    assert "data=libritts_phasea_clean100_holdout" in tts_log
    assert f"data.holdout_manifest={env['TTS_HOLDOUT_MANIFEST']}" in tts_log

    assert "task=unified_shared_trunk" in unified_log
    assert "trainer=phasea_unified" in unified_log
    assert f"data.asr.dataset_root={env['ASR_TRAIN_ROOT']}" in unified_log
    assert f"data.tts.dataset_root={env['TTS_ROOT']}" in unified_log
    assert f"data.tts.holdout_manifest={env['TTS_HOLDOUT_MANIFEST']}" in unified_log
    assert stdout == ""


def test_phasea_orchestrator_gate_mode_can_keep_bounded_anchor_eval_before_unified(tmp_path: Path) -> None:
    env = _phasea_orchestrator_env(tmp_path)
    env["PHASEA_U0_MODE"] = "gate"
    env["ASR_GATE_STEPS"] = "20000"
    env["TTS_GATE_STEPS"] = "30000"
    env["PHASEA_U0_GATE_SKIP_ANCHOR_EVAL"] = "0"
    env["BLOCK_ANCHOR_TRAINS"] = "1"

    process = subprocess.Popen(
        ["bash", str(REPO_ROOT / "scripts" / "launch_phasea_u0_orchestrator.sh")],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    trace_path = tmp_path / "trace.log"
    trace_lines = _wait_for_trace_lines(
        trace_path,
        ("python -m src.train task=asr_only", "python -m src.train task=tts_only"),
    )
    assert not any("task=unified_shared_trunk" in line for line in trace_lines)
    assert not any("-m src.evaluate task=asr_only" in line for line in trace_lines)
    assert not any("-m src.evaluate task=tts_only" in line for line in trace_lines)

    Path(env["BLOCK_ANCHOR_RELEASE_FILE"]).write_text("release\n")
    stdout, stderr = process.communicate(timeout=5)
    assert process.returncode == 0, stderr

    trace_lines = trace_path.read_text().splitlines()
    assert _trace_index(trace_lines, "python -m src.evaluate task=asr_only") > _trace_index(
        trace_lines,
        "python -m src.train task=asr_only",
    )
    assert _trace_index(trace_lines, "python -m src.evaluate task=tts_only") > _trace_index(
        trace_lines,
        "python -m src.train task=tts_only",
    )
    assert _trace_index(trace_lines, "task=unified_shared_trunk") > _trace_index(
        trace_lines,
        "python -m src.evaluate task=asr_only",
    )
    assert _trace_index(trace_lines, "task=unified_shared_trunk") > _trace_index(
        trace_lines,
        "python -m src.evaluate task=tts_only",
    )
    assert stdout == ""
