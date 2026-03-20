#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.unified.speecht5_official_base import (
    canonical_official_speecht5_base_artifact_dir,
    convert_official_speecht5_base_checkpoint,
    resolve_official_speecht5_base_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert the official SpeechT5 base checkpoint into an HF-aligned module-bundle artifact."
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write the converted official-base module bundle. Defaults to the canonical repo-local artifact path.",
    )
    parser.add_argument("--repo-id", default="ajyy/SpeechT5", help="Official SpeechT5 checkpoint repo id.")
    parser.add_argument("--checkpoint-file", default="speecht5_base.pt", help="Official SpeechT5 checkpoint filename.")
    parser.add_argument(
        "--raw-checkpoint-path",
        default=None,
        help="Optional local path to a raw official checkpoint. If omitted, the script resolves it from the Hugging Face Hub.",
    )
    parser.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache dir for checkpoint resolution.")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require the raw official checkpoint to already exist in the local Hugging Face cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = (
        canonical_official_speecht5_base_artifact_dir(
            repo_id=str(args.repo_id),
            checkpoint_file=str(args.checkpoint_file),
        )
        if args.output_dir in (None, "", "null")
        else Path(args.output_dir)
    )
    raw_checkpoint_path = (
        Path(args.raw_checkpoint_path)
        if args.raw_checkpoint_path is not None
        else resolve_official_speecht5_base_checkpoint(
            repo_id=str(args.repo_id),
            checkpoint_file=str(args.checkpoint_file),
            local_files_only=bool(args.local_files_only),
            cache_dir=None if args.cache_dir in (None, "", "null") else str(args.cache_dir),
        )
    )
    metadata = convert_official_speecht5_base_checkpoint(
        raw_checkpoint_path,
        output_dir,
        repo_id=str(args.repo_id),
        checkpoint_file=str(args.checkpoint_file),
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
