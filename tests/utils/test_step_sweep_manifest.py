from pathlib import Path

from src.utils.step_sweep_manifest import (
    available_requested_steps,
    latest_available_requested_step,
)


def touch_checkpoint(root: Path, row_name: str, step: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{row_name}_step{step}.pt").write_text("stub")


def test_available_requested_steps_only_returns_existing_requested_steps(tmp_path: Path) -> None:
    checkpoint_root = tmp_path / "checkpoints"
    row_name = "shared_trunk_baseline_460h_200k"
    touch_checkpoint(checkpoint_root, row_name, 10000)
    touch_checkpoint(checkpoint_root, row_name, 30000)
    touch_checkpoint(checkpoint_root, row_name, 60000)

    steps = available_requested_steps(
        checkpoint_root=checkpoint_root,
        row_name=row_name,
        requested_steps=[50000, 10000, 30000, 20000],
    )

    assert steps == [10000, 30000]


def test_latest_available_requested_step_returns_highest_existing_requested_step(tmp_path: Path) -> None:
    checkpoint_root = tmp_path / "checkpoints"
    row_name = "shared_trunk_baseline_460h_200k"
    touch_checkpoint(checkpoint_root, row_name, 20000)
    touch_checkpoint(checkpoint_root, row_name, 70000)
    touch_checkpoint(checkpoint_root, row_name, 90000)

    latest = latest_available_requested_step(
        checkpoint_root=checkpoint_root,
        row_name=row_name,
        requested_steps=[10000, 20000, 40000, 70000],
    )

    assert latest == 70000


def test_latest_available_requested_step_returns_none_when_nothing_matches(tmp_path: Path) -> None:
    checkpoint_root = tmp_path / "checkpoints"
    row_name = "shared_trunk_baseline_460h_200k"
    touch_checkpoint(checkpoint_root, row_name, 120000)

    latest = latest_available_requested_step(
        checkpoint_root=checkpoint_root,
        row_name=row_name,
        requested_steps=[10000, 20000, 30000],
    )

    assert latest is None
