from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "build_speaker_embedding_cache.py"
)


def _load_builder_module():
    spec = importlib.util.spec_from_file_location("build_speaker_embedding_cache", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_select_audio_paths_for_shard_uses_stable_stride_partitioning() -> None:
    module = _load_builder_module()
    audio_paths = [Path(f"utt_{index:02d}.wav") for index in range(10)]

    selected = module._select_audio_paths_for_shard(audio_paths, shard_index=1, num_shards=3)

    assert selected == [audio_paths[1], audio_paths[4], audio_paths[7]]


def test_build_cache_for_audio_paths_batches_waveforms_and_uses_requested_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module = _load_builder_module()
    dataset_root = tmp_path / "dataset"
    output_dir = tmp_path / "cache"
    audio_paths = [
        dataset_root / "train-clean-100" / "1" / "1" / "utt_0.wav",
        dataset_root / "train-clean-100" / "1" / "1" / "utt_1.wav",
        dataset_root / "train-clean-100" / "1" / "1" / "utt_2.wav",
    ]
    for audio_path in audio_paths:
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        audio_path.write_bytes(b"placeholder")

    seen_batch_sizes: list[int] = []
    seen_devices: list[torch.device] = []

    def _fake_load_waveform(audio_path: Path, sample_rate_hz: int) -> torch.Tensor:
        del sample_rate_hz
        index = int(audio_path.stem.split("_")[-1])
        return torch.full((8 + index,), float(index + 1))

    def _fake_compute_continuous_speaker_embeddings(
        *,
        ref_audio: torch.Tensor,
        ref_audio_lens: torch.Tensor,
        sample_rate_hz: int,
        backend_name: str,
        target_dim: int,
        device: torch.device,
    ) -> torch.Tensor:
        del sample_rate_hz, backend_name
        seen_batch_sizes.append(ref_audio.shape[0])
        seen_devices.append(device)
        assert ref_audio_lens.tolist() == [8, 9] or ref_audio_lens.tolist() == [10]
        return torch.arange(ref_audio.shape[0] * target_dim, dtype=torch.float32).reshape(ref_audio.shape[0], target_dim)

    monkeypatch.setattr(module, "_load_waveform", _fake_load_waveform)
    monkeypatch.setattr(module, "compute_continuous_speaker_embeddings", _fake_compute_continuous_speaker_embeddings)

    processed, skipped = module.build_cache_for_audio_paths(
        audio_paths=audio_paths,
        dataset_root=dataset_root,
        output_dir=output_dir,
        backend_name="wavlm_base_plus_sv",
        sample_rate_hz=16_000,
        target_dim=4,
        batch_size=2,
        device=torch.device("cuda:2"),
        overwrite=False,
    )

    assert (processed, skipped) == (3, 0)
    assert seen_batch_sizes == [2, 1]
    assert seen_devices == [torch.device("cuda:2"), torch.device("cuda:2")]
    assert sorted(path.relative_to(output_dir).as_posix() for path in output_dir.rglob("*.pt")) == [
        "train-clean-100/1/1/utt_0.pt",
        "train-clean-100/1/1/utt_1.pt",
        "train-clean-100/1/1/utt_2.pt",
    ]
