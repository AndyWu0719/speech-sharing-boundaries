from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable


def _checkpoint_path(checkpoint_root: Path, row_name: str, step: int) -> Path:
    return checkpoint_root / f"{row_name}_step{step}.pt"


def _summary_path(output_root: Path, step: int) -> Path:
    return output_root / f"step{step}" / "summary.json"


def available_requested_steps(
    *,
    checkpoint_root: Path,
    row_name: str,
    requested_steps: Iterable[int],
) -> list[int]:
    unique_steps = sorted({int(step) for step in requested_steps})
    return [
        step
        for step in unique_steps
        if _checkpoint_path(checkpoint_root, row_name, step).exists()
    ]


def latest_available_requested_step(
    *,
    checkpoint_root: Path,
    row_name: str,
    requested_steps: Iterable[int],
) -> int | None:
    available = available_requested_steps(
        checkpoint_root=checkpoint_root,
        row_name=row_name,
        requested_steps=requested_steps,
    )
    return available[-1] if available else None


def completed_requested_steps(
    *,
    output_root: Path,
    requested_steps: Iterable[int],
) -> list[int]:
    completed: list[int] = []
    for step in sorted({int(step) for step in requested_steps}):
        summary_path = _summary_path(output_root, step)
        if not summary_path.exists():
            continue
        try:
            payload = json.loads(summary_path.read_text())
        except Exception:
            continue
        if payload.get("status") == "completed":
            completed.append(step)
    return completed


def _usage() -> int:
    print(
        "usage: python -m src.utils.step_sweep_manifest "
        "<available|latest|completed> <root> <row_or_output_root> [step ...]",
        file=sys.stderr,
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 3:
        return _usage()

    command = args[0]
    root = Path(args[1])
    third = args[2]
    steps = [int(step) for step in args[3:]]

    if command == "available":
        for step in available_requested_steps(
            checkpoint_root=root,
            row_name=third,
            requested_steps=steps,
        ):
            print(step)
        return 0

    if command == "latest":
        latest = latest_available_requested_step(
            checkpoint_root=root,
            row_name=third,
            requested_steps=steps,
        )
        if latest is None:
            return 1
        print(latest)
        return 0

    if command == "completed":
        for step in completed_requested_steps(
            output_root=root,
            requested_steps=steps,
        ):
            print(step)
        return 0

    return _usage()


if __name__ == "__main__":
    raise SystemExit(main())
