#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.nn.utils.rnn import pad_sequence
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
    parser.add_argument("--target-dim", type=int, default=512, help="Expected speaker embedding dimensionality")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device for embedding extraction, e.g. auto, cpu, cuda, cuda:0",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Number of utterances per embedding forward pass")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of disjoint shards to process")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based shard index within --num-shards")
    parser.add_argument("--print-every", type=int, default=100, help="Progress print cadence in processed utterances")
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


def _select_audio_paths_for_shard(audio_paths: list[Path], *, shard_index: int, num_shards: int) -> list[Path]:
    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, received {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index must be in [0, {num_shards}), received {shard_index}")
    return list(audio_paths[shard_index::num_shards])


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _pending_audio_paths(
    *,
    audio_paths: list[Path],
    dataset_root: Path,
    output_dir: Path,
    overwrite: bool,
) -> tuple[list[Path], int]:
    pending: list[Path] = []
    skipped = 0
    for audio_path in audio_paths:
        cache_path = _cache_path_for(audio_path, dataset_root, output_dir)
        if cache_path.exists() and not overwrite:
            skipped += 1
            continue
        pending.append(audio_path)
    return pending, skipped


def _iter_batches(audio_paths: list[Path], batch_size: int) -> list[list[Path]]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, received {batch_size}")
    return [audio_paths[start : start + batch_size] for start in range(0, len(audio_paths), batch_size)]


def build_cache_for_audio_paths(
    *,
    audio_paths: list[Path],
    dataset_root: Path,
    output_dir: Path,
    backend_name: str,
    sample_rate_hz: int,
    target_dim: int,
    batch_size: int,
    device: torch.device,
    overwrite: bool,
    print_every: int = 100,
) -> tuple[int, int]:
    pending_audio_paths, skipped = _pending_audio_paths(
        audio_paths=audio_paths,
        dataset_root=dataset_root,
        output_dir=output_dir,
        overwrite=overwrite,
    )
    processed = 0
    for batch_audio_paths in _iter_batches(pending_audio_paths, batch_size):
        waveforms = [_load_waveform(audio_path, sample_rate_hz) for audio_path in batch_audio_paths]
        waveform_lens = torch.tensor([waveform.shape[0] for waveform in waveforms], dtype=torch.long)
        padded_waveforms = pad_sequence(waveforms, batch_first=True)
        embeddings = compute_continuous_speaker_embeddings(
            ref_audio=padded_waveforms,
            ref_audio_lens=waveform_lens,
            sample_rate_hz=sample_rate_hz,
            backend_name=backend_name,
            target_dim=target_dim,
            device=device,
        ).cpu()

        for audio_path, embedding in zip(batch_audio_paths, embeddings, strict=True):
            cache_path = _cache_path_for(audio_path, dataset_root, output_dir)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "speaker_embedding": embedding.unsqueeze(0),
                    "backend_name": backend_name,
                    "sample_rate_hz": int(sample_rate_hz),
                    "source_audio_path": str(audio_path),
                },
                cache_path,
            )
            processed += 1
            if print_every > 0 and processed % print_every == 0:
                print(f"processed={processed} skipped={skipped} last={audio_path}")

    return processed, skipped


def main() -> None:
    args = _parse_args()
    splits = tuple(args.splits) if args.splits else ("train-clean-100",)
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    audio_paths = _iter_audio_paths(dataset_root, splits)
    audio_paths = _select_audio_paths_for_shard(
        audio_paths,
        shard_index=int(args.shard_index),
        num_shards=int(args.num_shards),
    )
    device = _resolve_device(str(args.device))

    output_dir.mkdir(parents=True, exist_ok=True)
    processed, skipped = build_cache_for_audio_paths(
        audio_paths=audio_paths,
        dataset_root=dataset_root,
        output_dir=output_dir,
        backend_name=str(args.backend),
        sample_rate_hz=int(args.sample_rate_hz),
        target_dim=int(args.target_dim),
        batch_size=int(args.batch_size),
        device=device,
        overwrite=bool(args.overwrite),
        print_every=int(args.print_every),
    )

    print(
        "speaker_embedding_cache_complete "
        f"processed={processed} skipped={skipped} device={device} output_dir={output_dir}"
    )


if __name__ == "__main__":
    main()
