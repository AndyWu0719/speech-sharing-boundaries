from pathlib import Path

import pytest
import torch
import torchaudio
from hydra import compose, initialize_config_dir

from src.data.libritts import LibriTTSDataset
from src.tasks.tts_task import TTSTask


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _build_length_mismatch_libritts(root: Path) -> Path:
    sample_rate_hz = 24_000
    entries = [
        ("41", "12", "41_12_000001", "short sample", 0.35, 220.0),
        ("42", "15", "42_15_000001", "long sample", 3.5, 330.0),
    ]
    for speaker_id, chapter_id, utterance_id, text, duration_s, frequency_hz in entries:
        chapter_root = root / "train-clean-100" / speaker_id / chapter_id
        chapter_root.mkdir(parents=True, exist_ok=True)
        steps = int(sample_rate_hz * duration_s)
        waveform = torch.sin(torch.linspace(0.0, duration_s * frequency_hz, steps=steps)).unsqueeze(0)
        torchaudio.save(str(chapter_root / f"{utterance_id}.wav"), waveform, sample_rate_hz)
        (chapter_root / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def test_libritts_repair_dataset_filters_overlength_examples_when_configured(tmp_path: Path) -> None:
    corpus_root = _build_length_mismatch_libritts(tmp_path / "libritts")

    dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=22_050,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        mel_backend="hifigan_v3_ljspeech",
        max_mel_frames=64,
        overlength_policy="filter",
    )

    assert len(dataset) == 1
    assert dataset[0].utterance_id == "41_12_000001"


def test_tts_task_raises_clear_error_before_decoder_for_oversized_batch(tmp_path: Path) -> None:
    corpus_root = _build_length_mismatch_libritts(tmp_path / "libritts")
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair",
        "model=tts_speecht5_repair",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "data.batch_size=2",
        "data.num_workers=0",
        "data.max_mel_frames=null",
        "model.d_model=64",
        "model.ffn_dim=256",
        "model.num_heads=4",
        "model.encoder_layers=2",
        "model.decoder_layers=2",
        "model.speaker_embedding_dim=32",
        "model.num_speakers=64",
        "model.max_text_positions=128",
        "model.max_speech_positions=64",
        f"data.dataset_root={corpus_root}",
        "data.split=train-clean-100",
    )

    task = TTSTask(cfg)

    with pytest.raises(ValueError, match=r"TTS batch mel length \d+ exceeds model.max_speech_positions=64"):
        task.run_train(1)
