#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import torchaudio

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.models.baselines.speaker_embeddings import compute_continuous_speaker_embeddings


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a cache of continuous speaker embeddings for LibriTTS-style corpora. "
            "The cache preserves the dataset-relative audio layout and writes one .pt file per utterance."
        )
    )
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root directory containing LibriTTS splits")
    parser.add_argument(
        "--split",
        action="append",
        dest="splits",
        default=[],
        help="Split name to process, e.g. train-clean-100. Repeat for multiple splits.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output cache directory")
    parser.add_argument(
        "--backend",
        type=str,
        default="wavlm_base_plus_sv",
        help="Speaker embedding backend name understood by src.models.baselines.speaker_embeddings",
    )
    parser.add_argument("--sample-rate-hz", type=int, default=16_000, help="Target waveform sample rate")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing cached .pt files")
    return parser.parse_args()


def _iter_audio_paths(dataset_root: Path, splits: tuple[str, ...]) -> list[Path]:
    audio_paths: list[Path] = []
    for split_name in splits:
        split_root = dataset_root / split_name
        if not split_root.exists():
            raise FileNotFoundError(f"Split path does not exist: {split_root}")
        audio_paths.extend(sorted(split_root.rglob("*.wav")))
        audio_paths.extend(sorted(split_root.rglob("*.flac")))
    if not audio_paths:
        raise ValueError(f"No audio files found under {dataset_root} for splits {splits}")
    return sorted(audio_paths)


def _load_waveform(audio_path: Path, sample_rate_hz: int) -> torch.Tensor:
    waveform, source_sample_rate_hz = torchaudio.load(audio_path)
    waveform = waveform.mean(dim=0)
    if source_sample_rate_hz != sample_rate_hz:
        waveform = torchaudio.functional.resample(waveform, source_sample_rate_hz, sample_rate_hz)
    return waveform


def _cache_path_for(audio_path: Path, dataset_root: Path, output_dir: Path) -> Path:
    return output_dir / audio_path.relative_to(dataset_root).with_suffix(".pt")


def main() -> None:
    args = _parse_args()
    splits = tuple(args.splits) if args.splits else ("train-clean-100",)
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    audio_paths = _iter_audio_paths(dataset_root, splits)

    output_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    for audio_path in audio_paths:
        cache_path = _cache_path_for(audio_path, dataset_root, output_dir)
        if cache_path.exists() and not args.overwrite:
            skipped += 1
            continue

        waveform = _load_waveform(audio_path, args.sample_rate_hz)
        embedding = compute_continuous_speaker_embeddings(
            ref_audio=waveform.unsqueeze(0),
            ref_audio_lens=torch.tensor([waveform.shape[0]], dtype=torch.long),
            sample_rate_hz=args.sample_rate_hz,
            backend_name=str(args.backend),
            target_dim=512,
            device=torch.device("cpu"),
        ).cpu()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "speaker_embedding": embedding,
                "backend_name": str(args.backend),
                "sample_rate_hz": int(args.sample_rate_hz),
                "source_audio_path": str(audio_path),
            },
            cache_path,
        )
        processed += 1
        if processed % 100 == 0:
            print(f"processed={processed} skipped={skipped} last={audio_path}")

    print(
        "speaker_embedding_cache_complete "
        f"processed={processed} skipped={skipped} output_dir={output_dir}"
    )


if __name__ == "__main__":
    main()
