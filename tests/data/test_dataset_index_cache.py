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


def test_libritts_dataset_uses_cached_mel_without_loading_audio(tmp_path: Path, monkeypatch) -> None:
    corpus_root = _build_libritts_fixture(tmp_path / "libritts")
    cache_root = tmp_path / "mel_cache"
    cached_mel = torch.full((7, 80), 0.25)
    cache_path = cache_root / "train-clean-100" / "41" / "12" / "41_12_000001.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mel": cached_mel}, cache_path)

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
        reference_mode="none",
        mel_cache_dir=cache_root,
    )

    def fail_load(*args, **kwargs):  # pragma: no cover - exercised via assertion
        raise AssertionError("torchaudio.load should not be called when mel cache is available")

    monkeypatch.setattr(torchaudio, "load", fail_load)

    item = dataset[0]
    assert torch.allclose(item.mel, cached_mel)


def test_libritts_dataset_can_skip_audio_loading_when_mel_and_speaker_caches_exist(tmp_path: Path, monkeypatch) -> None:
    corpus_root = _build_same_speaker_reference_fixture(tmp_path / "libritts")
    mel_cache_root = tmp_path / "mel_cache"
    speaker_cache_root = tmp_path / "speaker_cache"

    for utterance_id, fill_value in {
        "41_12_000001": 0.1,
        "41_12_000002": 0.2,
        "42_15_000001": 0.3,
        "42_15_000002": 0.4,
    }.items():
        speaker_id, chapter_id, *_ = utterance_id.split("_")
        mel_path = mel_cache_root / "train-clean-100" / speaker_id / chapter_id / f"{utterance_id}.pt"
        mel_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"mel": torch.full((6, 80), fill_value)}, mel_path)

    for utterance_id, embedding in {
        "41_12_000001": torch.full((1, 8), 0.1),
        "41_12_000002": torch.full((1, 8), 0.2),
        "42_15_000001": torch.full((1, 8), 0.3),
        "42_15_000002": torch.full((1, 8), 0.4),
    }.items():
        speaker_id, chapter_id, *_ = utterance_id.split("_")
        cache_path = speaker_cache_root / "train-clean-100" / speaker_id / chapter_id / f"{utterance_id}.pt"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"speaker_embedding": embedding}, cache_path)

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
        mel_cache_dir=mel_cache_root,
        speaker_embedding_cache_dir=speaker_cache_root,
    )

    def fail_load(*args, **kwargs):  # pragma: no cover - exercised via assertion
        raise AssertionError("torchaudio.load should not be called when mel and speaker caches are available")

    monkeypatch.setattr(torchaudio, "load", fail_load)

    item = dataset[0]
    assert item.ref_audio is None
    assert item.speaker_embedding is not None
    assert torch.allclose(item.mel, torch.full((6, 80), 0.1))


def _build_same_speaker_reference_fixture(root: Path) -> Path:
    sample_rate_hz = 16_000
    utterances = [
        ("41", "12", "41_12_000001", "first speaker anchor", 180.0, 0.40),
        ("41", "12", "41_12_000002", "first speaker heldout", 260.0, 0.32),
        ("42", "15", "42_15_000001", "second speaker anchor", 220.0, 0.38),
        ("42", "15", "42_15_000002", "second speaker heldout", 300.0, 0.29),
    ]
    for speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in utterances:
        chapter_root = root / "train-clean-100" / speaker_id / chapter_id
        chapter_root.mkdir(parents=True, exist_ok=True)
        steps = int(sample_rate_hz * duration_s)
        waveform = torch.sin(torch.linspace(0, frequency_hz, steps=steps)).unsqueeze(0)
        torchaudio.save(str(chapter_root / f"{utterance_id}.wav"), waveform, sample_rate_hz)
        (chapter_root / f"{utterance_id}.normalized.txt").write_text(text)
    return root
