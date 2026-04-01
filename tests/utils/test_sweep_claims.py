import json
import os
import time
from pathlib import Path

from src.utils.sweep_claims import ClaimStatus, release_claim, try_claim


def write_summary(path: Path, status: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": status}))


def test_try_claim_succeeds_when_unclaimed(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    claim_path = tmp_path / "claim.json"

    status, payload = try_claim(
        summary_path=summary_path,
        claim_path=claim_path,
        owner_pid=12345,
        owner_id="gpu0-step20000",
    )

    assert status is ClaimStatus.CLAIMED
    assert payload["owner_id"] == "gpu0-step20000"
    assert claim_path.exists()


def test_try_claim_skips_completed_summary(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    claim_path = tmp_path / "claim.json"
    write_summary(summary_path, "completed")

    status, payload = try_claim(
        summary_path=summary_path,
        claim_path=claim_path,
        owner_pid=12345,
        owner_id="gpu0-step20000",
    )

    assert status is ClaimStatus.COMPLETED
    assert payload is None
    assert not claim_path.exists()


def test_try_claim_rejects_live_owner(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    claim_path = tmp_path / "claim.json"
    current_pid = 1
    status, _ = try_claim(
        summary_path=summary_path,
        claim_path=claim_path,
        owner_pid=current_pid,
        owner_id="existing",
    )
    assert status is ClaimStatus.CLAIMED

    status, payload = try_claim(
        summary_path=summary_path,
        claim_path=claim_path,
        owner_pid=99999998,
        owner_id="new-owner",
    )

    assert status is ClaimStatus.HELD
    assert payload["owner_id"] == "existing"


def test_try_claim_reclaims_live_owner_when_progress_is_stale(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    claim_path = tmp_path / "claim.json"
    write_summary(summary_path, "running")
    claim_path.write_text(
        json.dumps(
            {
                "owner_pid": 1,
                "owner_id": "existing",
                "claimed_at": "2026-03-30T09:00:00",
            }
        )
    )
    old = time.time() - 3600
    os.utime(summary_path, (old, old))
    os.utime(claim_path, (old, old))

    status, payload = try_claim(
        summary_path=summary_path,
        claim_path=claim_path,
        owner_pid=12345,
        owner_id="fresh-owner",
        stale_after_seconds=60,
    )

    assert status is ClaimStatus.CLAIMED
    assert payload["owner_id"] == "fresh-owner"


def test_try_claim_keeps_live_owner_when_progress_is_fresh(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    claim_path = tmp_path / "claim.json"
    write_summary(summary_path, "running")
    claim_path.write_text(
        json.dumps(
            {
                "owner_pid": 1,
                "owner_id": "existing",
                "claimed_at": "2026-03-30T09:00:00",
            }
        )
    )

    status, payload = try_claim(
        summary_path=summary_path,
        claim_path=claim_path,
        owner_pid=12345,
        owner_id="fresh-owner",
        stale_after_seconds=3600,
    )

    assert status is ClaimStatus.HELD
    assert payload["owner_id"] == "existing"


def test_try_claim_replaces_stale_claim(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    claim_path = tmp_path / "claim.json"
    claim_path.write_text(
        json.dumps(
            {
                "owner_pid": 99999998,
                "owner_id": "stale-owner",
                "claimed_at": "2026-03-30T09:00:00",
            }
        )
    )

    status, payload = try_claim(
        summary_path=summary_path,
        claim_path=claim_path,
        owner_pid=12345,
        owner_id="fresh-owner",
    )

    assert status is ClaimStatus.CLAIMED
    assert payload["owner_id"] == "fresh-owner"


def test_try_claim_holds_fresh_malformed_claim_file(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    claim_path = tmp_path / "claim.json"
    claim_path.write_text("")

    status, payload = try_claim(
        summary_path=summary_path,
        claim_path=claim_path,
        owner_pid=12345,
        owner_id="fresh-owner",
        malformed_claim_grace_seconds=3600,
    )

    assert status is ClaimStatus.HELD
    assert payload is not None
    assert payload["owner_id"] == "<pending-claim>"


def test_release_claim_is_owner_scoped(tmp_path: Path) -> None:
    claim_path = tmp_path / "claim.json"
    claim_path.write_text(
        json.dumps(
            {
                "owner_pid": 12345,
                "owner_id": "gpu0-step20000",
                "claimed_at": "2026-03-30T09:00:00",
            }
        )
    )

    assert not release_claim(claim_path, owner_pid=54321, owner_id="other")
    assert claim_path.exists()
    assert release_claim(claim_path, owner_pid=12345, owner_id="gpu0-step20000")
    assert not claim_path.exists()
