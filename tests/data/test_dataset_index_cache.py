from pathlib import Path

import torch
import torchaudio

from src.data.librispeech import LibriSpeechDataset
from src.data.libritts import LibriTTSDataset


def _build_librispeech_fixture(root: Path) -> Path:
    split_root = root / "train-clean-100" / "1001" / "2001"
    split_root.mkdir(parents=True, exist_ok=True)
    utterance_id = "1001-2001-0001"
    waveform = torch.sin(torch.linspace(0.0, 32.0, steps=16_000)).unsqueeze(0)
    torchaudio.save(str(split_root / f"{utterance_id}.wav"), waveform, 16_000)
    (split_root / "1001-2001.trans.txt").write_text(f"{utterance_id} hello cached world\n")
    return root


def _build_libritts_fixture(root: Path) -> Path:
    sample_rate_hz = 16_000
    entries = [
        ("41", "12", "41_12_000001", "sample one", 0.35, 220.0),
        ("41", "12", "41_12_000002", "sample two", 0.38, 240.0),
    ]
    for speaker_id, chapter_id, utterance_id, text, duration_s, frequency_hz in entries:
        chapter_root = root / "train-clean-100" / speaker_id / chapter_id
        chapter_root.mkdir(parents=True, exist_ok=True)
        steps = int(sample_rate_hz * duration_s)
        waveform = torch.sin(torch.linspace(0.0, duration_s * frequency_hz, steps=steps)).unsqueeze(0)
        torchaudio.save(str(chapter_root / f"{utterance_id}.wav"), waveform, sample_rate_hz)
        (chapter_root / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def test_librispeech_dataset_can_reuse_persisted_index_cache_without_rescanning(tmp_path: Path) -> None:
    corpus_root = _build_librispeech_fixture(tmp_path / "librispeech")
    cache_root = tmp_path / "cache"

    dataset = LibriSpeechDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16_000,
        index_cache_dir=cache_root,
    )
    assert len(dataset) == 1
    cache_files = list(cache_root.glob("librispeech_*.pt"))
    assert len(cache_files) == 1

    transcript_path = corpus_root / "train-clean-100" / "1001" / "2001" / "1001-2001.trans.txt"
    transcript_path.unlink()

    cached_dataset = LibriSpeechDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16_000,
        index_cache_dir=cache_root,
    )
    assert len(cached_dataset) == 1
    assert cached_dataset[0].text == "hello cached world"


def test_libritts_dataset_can_reuse_persisted_index_cache_without_rescanning(tmp_path: Path) -> None:
    corpus_root = _build_libritts_fixture(tmp_path / "libritts")
    cache_root = tmp_path / "cache"

    dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16_000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend="speecht5_tts",
        speecht5_processor_name_or_path="hf-internal-testing/tiny-random-SpeechT5ForTextToSpeech",
        speecht5_local_files_only=False,
        max_mel_frames=2560,
        overlength_policy="filter",
        reference_mode="same_speaker_audio",
        index_cache_dir=cache_root,
    )
    assert len(dataset) == 2
    cache_files = sorted(cache_root.glob("libritts_*.pt"))
    assert len(cache_files) == 1

    for transcript_path in corpus_root.rglob("*.normalized.txt"):
        transcript_path.unlink()

    cached_dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=16_000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend="speecht5_tts",
        speecht5_processor_name_or_path="hf-internal-testing/tiny-random-SpeechT5ForTextToSpeech",
        speecht5_local_files_only=False,
        max_mel_frames=2560,
        overlength_policy="filter",
        reference_mode="same_speaker_audio",
        index_cache_dir=cache_root,
    )
    assert len(cached_dataset) == 2
    item = cached_dataset[0]
    assert item.text.startswith("sample")
    assert item.ref_audio is not None
