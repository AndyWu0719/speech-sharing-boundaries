#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_ROOT = Path("/data0/determined/users/andywu/data/raw/LibriTTS_R/train")
DEFAULT_SOURCE_SPLIT = "train-clean-100"
DEFAULT_DEST_SPLIT = "eval-heldout"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "manifests" / "libritts_train_clean_100_phasea_holdout.tsv"
DEFAULT_SUMMARY = REPO_ROOT / "data" / "manifests" / "libritts_train_clean_100_phasea_holdout_summary.json"
SELECTION_POLICY = "one_utterance_per_speaker_keep_last_lexicographic_with_train_remainder"


@dataclass(frozen=True)
class HoldoutItem:
    utterance_id: str
    speaker_id: str
    chapter_id: str
    normalized_text: str
    source_split: str
    dest_split: str
    source_dir: Path
    dest_dir: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the LibriTTS Phase A speaker-preserving holdout split.")
    parser.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--source-split", default=DEFAULT_SOURCE_SPLIT)
    parser.add_argument("--dest-split", default=DEFAULT_DEST_SPLIT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def collect_utterances(source_root: Path) -> dict[str, list[tuple[str, Path, str, str]]]:
    per_speaker: dict[str, list[tuple[str, Path, str, str]]] = defaultdict(list)
    for normalized_path in sorted(source_root.rglob("*.normalized.txt")):
        utterance_id = normalized_path.stem.replace(".normalized", "")
        speaker_id, chapter_id = normalized_path.relative_to(source_root).parts[:2]
        normalized_text = normalized_path.read_text().strip()
        per_speaker[speaker_id].append((utterance_id, normalized_path.parent, chapter_id, normalized_text))
    return per_speaker


def select_holdout_items(source_root: Path, dest_root: Path) -> list[HoldoutItem]:
    per_speaker = collect_utterances(source_root)
    selected: list[HoldoutItem] = []
    for speaker_id, utterances in sorted(per_speaker.items()):
        if len(utterances) < 2:
            continue
        utterance_id, chapter_dir, chapter_id, normalized_text = sorted(utterances, key=lambda item: item[0])[-1]
        selected.append(
            HoldoutItem(
                utterance_id=utterance_id,
                speaker_id=speaker_id,
                chapter_id=chapter_id,
                normalized_text=normalized_text,
                source_split=source_root.name,
                dest_split=dest_root.name,
                source_dir=chapter_dir,
                dest_dir=dest_root / speaker_id / chapter_id,
            )
        )
    return selected


def write_manifest(manifest_path: Path, selected: list[HoldoutItem]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "utterance_id\tspeaker_id\tchapter_id\tnormalized_text\tsource_split\tdest_split\tselection_policy\n"
    )
    rows = [
        f"{item.utterance_id}\t{item.speaker_id}\t{item.chapter_id}\t{item.normalized_text}\t"
        f"{item.source_split}\t{item.dest_split}\t{SELECTION_POLICY}\n"
        for item in selected
    ]
    manifest_path.write_text(header + "".join(rows))


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def materialize_eval_split(selected: list[HoldoutItem]) -> None:
    chapter_to_items: dict[Path, list[HoldoutItem]] = defaultdict(list)
    for item in selected:
        chapter_to_items[item.source_dir].append(item)

    for source_chapter_dir, items in chapter_to_items.items():
        dest_chapter_dir = items[0].dest_dir
        dest_chapter_dir.mkdir(parents=True, exist_ok=True)

        book_tsv = source_chapter_dir / f"{items[0].speaker_id}_{items[0].chapter_id}.book.tsv"
        if book_tsv.exists():
            _hardlink_or_copy(book_tsv, dest_chapter_dir / book_tsv.name)

        source_trans_tsv = source_chapter_dir / f"{items[0].speaker_id}_{items[0].chapter_id}.trans.tsv"
        selected_ids = {item.utterance_id for item in items}
        trans_lines: list[str] = []
        if source_trans_tsv.exists():
            for line in source_trans_tsv.read_text().splitlines():
                if not line.strip():
                    continue
                utterance_id = line.split("\t", 1)[0]
                if utterance_id in selected_ids:
                    trans_lines.append(line)
        if trans_lines:
            (dest_chapter_dir / source_trans_tsv.name).write_text("\n".join(trans_lines) + "\n")

        for item in items:
            for source_file in sorted(source_chapter_dir.glob(f"{item.utterance_id}.*")):
                _hardlink_or_copy(source_file, dest_chapter_dir / source_file.name)


def validate_split(source_root: Path, dest_root: Path, selected: list[HoldoutItem]) -> dict[str, object]:
    selected_ids = {item.utterance_id for item in selected}
    selected_speakers = {item.speaker_id for item in selected}
    train_counts: dict[str, int] = defaultdict(int)
    for normalized_path in source_root.rglob("*.normalized.txt"):
        utterance_id = normalized_path.stem.replace(".normalized", "")
        speaker_id = normalized_path.relative_to(source_root).parts[0]
        if utterance_id in selected_ids:
            continue
        train_counts[speaker_id] += 1

    missing_eval_files: list[str] = []
    for item in selected:
        if not any(item.dest_dir.glob(f"{item.utterance_id}.*")):
            missing_eval_files.append(item.utterance_id)

    invalid_remaining = sorted(speaker_id for speaker_id in selected_speakers if train_counts[speaker_id] < 1)
    dest_utterance_count = sum(1 for _ in dest_root.rglob("*.normalized.txt"))

    if missing_eval_files:
        raise RuntimeError(f"Missing eval-heldout files for utterances: {missing_eval_files[:10]}")
    if invalid_remaining:
        raise RuntimeError(f"Holdout policy removed all remaining train utterances for speakers: {invalid_remaining[:10]}")
    if dest_utterance_count != len(selected):
        raise RuntimeError(
            f"eval-heldout utterance count mismatch: expected {len(selected)}, found {dest_utterance_count}"
        )

    return {
        "selection_policy": SELECTION_POLICY,
        "source_root": str(source_root),
        "dest_root": str(dest_root),
        "selected_speakers": len(selected_speakers),
        "selected_utterances": len(selected),
        "remaining_train_speakers": len(train_counts),
        "remaining_train_utterances": sum(train_counts.values()),
    }


def main() -> None:
    args = parse_args()
    source_root = args.train_root / args.source_split
    dest_root = args.train_root / args.dest_split

    if not source_root.exists():
        raise FileNotFoundError(f"Source split does not exist: {source_root}")
    if dest_root.exists() and any(dest_root.iterdir()) and not args.force:
        raise RuntimeError(
            f"Destination split already exists and is non-empty: {dest_root}. "
            "Use --force only if you intentionally want to regenerate."
        )
    if dest_root.exists() and args.force:
        shutil.rmtree(dest_root)

    selected = select_holdout_items(source_root=source_root, dest_root=dest_root)
    write_manifest(args.manifest, selected)
    materialize_eval_split(selected)
    summary = validate_split(source_root=source_root, dest_root=dest_root, selected=selected)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
