from __future__ import annotations

import json
import os
import socket
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class ClaimStatus(str, Enum):
    CLAIMED = "claimed"
    COMPLETED = "completed"
    HELD = "held"


@dataclass
class ClaimResult:
    status: ClaimStatus
    payload: dict[str, Any] | None = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summary_completed(summary_path: Path) -> bool:
    if not summary_path.exists():
        return False
    try:
        payload = json.loads(summary_path.read_text())
    except Exception:
        return False
    return payload.get("status") == "completed"


def _pid_is_live(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _load_claim(claim_path: Path) -> dict[str, Any] | None:
    if not claim_path.exists():
        return None
    try:
        return json.loads(claim_path.read_text())
    except Exception:
        return None


def _claim_file_is_fresh(claim_path: Path, *, grace_seconds: float) -> bool:
    if grace_seconds <= 0:
        return False
    try:
        age_seconds = time.time() - claim_path.stat().st_mtime
    except FileNotFoundError:
        return False
    return age_seconds < grace_seconds


def _is_stale(
    *,
    summary_path: Path,
    claim_path: Path,
    stale_after_seconds: float,
) -> bool:
    if stale_after_seconds <= 0:
        return False
    candidate_paths = [p for p in (summary_path, claim_path) if p.exists()]
    if not candidate_paths:
        return False
    newest_mtime = max(p.stat().st_mtime for p in candidate_paths)
    return (time.time() - newest_mtime) > stale_after_seconds


def try_claim(
    *,
    summary_path: Path,
    claim_path: Path,
    owner_pid: int,
    owner_id: str,
    stale_after_seconds: float = 0.0,
    malformed_claim_grace_seconds: float = 5.0,
) -> tuple[ClaimStatus, dict[str, Any] | None]:
    claim_path.parent.mkdir(parents=True, exist_ok=True)

    while True:
        if _summary_completed(summary_path):
            return ClaimStatus.COMPLETED, None

        payload = {
            "owner_pid": owner_pid,
            "owner_id": owner_id,
            "hostname": socket.gethostname(),
            "claimed_at": _now_iso(),
        }

        try:
            fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            existing = _load_claim(claim_path)
            if _summary_completed(summary_path):
                return ClaimStatus.COMPLETED, None
            if existing is None:
                if _claim_file_is_fresh(
                    claim_path,
                    grace_seconds=malformed_claim_grace_seconds,
                ):
                    return ClaimStatus.HELD, {
                        "owner_pid": -1,
                        "owner_id": "<pending-claim>",
                    }
                claim_path.unlink(missing_ok=True)
                continue
            existing_pid = int(existing.get("owner_pid", -1))
            if _pid_is_live(existing_pid) and not _is_stale(
                summary_path=summary_path,
                claim_path=claim_path,
                stale_after_seconds=stale_after_seconds,
            ):
                return ClaimStatus.HELD, existing
            claim_path.unlink(missing_ok=True)
            continue
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            return ClaimStatus.CLAIMED, payload


def release_claim(claim_path: Path, *, owner_pid: int, owner_id: str) -> bool:
    existing = _load_claim(claim_path)
    if existing is None:
        return False
    if int(existing.get("owner_pid", -1)) != owner_pid:
        return False
    if existing.get("owner_id") != owner_id:
        return False
    claim_path.unlink(missing_ok=True)
    return True


def _usage() -> int:
    print(
        "usage: python -m src.utils.sweep_claims <claim|release> "
        "<summary_path> <claim_path> <owner_pid> <owner_id>",
        file=sys.stderr,
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 5:
        return _usage()

    command, summary_arg, claim_arg, owner_pid_arg, owner_id = args
    summary_path = Path(summary_arg)
    claim_path = Path(claim_arg)
    owner_pid = int(owner_pid_arg)

    if command == "claim":
        stale_after_seconds = float(os.environ.get("SWEEP_CLAIM_STALE_AFTER_SECONDS", "1800"))
        status, payload = try_claim(
            summary_path=summary_path,
            claim_path=claim_path,
            owner_pid=owner_pid,
            owner_id=owner_id,
            stale_after_seconds=stale_after_seconds,
        )
        if payload is not None:
            print(json.dumps(payload))
        if status is ClaimStatus.CLAIMED:
            return 0
        if status is ClaimStatus.COMPLETED:
            return 10
        return 11

    if command == "release":
        return 0 if release_claim(claim_path, owner_pid=owner_pid, owner_id=owner_id) else 1

    return _usage()


if __name__ == "__main__":
    raise SystemExit(main())
