import os
import math
import json
import struct
import subprocess
import sys
import wave
from pathlib import Path

from omegaconf import OmegaConf
import torch

from src.data.batch_types import ASRBatch, TTSBatch
from src.data.collators import ASRCollator, TTSCollator
from src.data.librispeech import LibriSpeechDataset
from src.data.libritts import LibriTTSDataset
from src.data.tokenizer import GraphemeTokenizer
from src.models.baselines.asr_ctc import ASRCTCModel
from src.models.baselines.tts_mel import TTSMelModel
from src.tasks.tts_task import TTSTask


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_wav(path: Path, sample_rate: int, duration_s: float, frequency_hz: float) -> None:
    num_samples = int(sample_rate * duration_s)
    amplitude = 0.2
    frames = bytearray()
    for sample_index in range(num_samples):
        value = amplitude * math.sin(2.0 * math.pi * frequency_hz * sample_index / sample_rate)
        frames.extend(struct.pack("<h", int(value * 32767.0)))

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(bytes(frames))


def _build_tiny_librispeech(root: Path) -> Path:
    split_dir = root / "train-clean-100" / "19" / "198"
    utterance_ids = ["19-198-0000", "19-198-0001"]
    texts = ["Shared content", "Acoustic details"]
    frequencies = [180.0, 240.0]
    durations = [0.35, 0.42]

    transcript_path = split_dir / "19-198.trans.txt"
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_lines = []
    for utterance_id, text, frequency_hz, duration_s in zip(utterance_ids, texts, frequencies, durations, strict=True):
        _write_wav(split_dir / f"{utterance_id}.wav", 16000, duration_s, frequency_hz)
        transcript_lines.append(f"{utterance_id} {text}\n")
    transcript_path.write_text("".join(transcript_lines))
    return root


def _build_split_specific_librispeech(root: Path) -> Path:
    entries = [
        ("train-clean-100", "19", "198", "19-198-0000", "Shared content", 180.0, 0.35),
        ("train-clean-100", "20", "199", "20-199-0000", "Acoustic details", 240.0, 0.42),
        ("dev-clean", "21", "200", "21-200-0000", "Held out decode", 260.0, 0.31),
    ]
    for split_name, speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in entries:
        split_dir = root / split_name / speaker_id / chapter_id
        transcript_path = split_dir / f"{speaker_id}-{chapter_id}.trans.txt"
        _write_wav(split_dir / f"{utterance_id}.wav", 16000, duration_s, frequency_hz)
        transcript_path.write_text(f"{utterance_id} {text}\n")
    return root


def _build_tiny_libritts(root: Path) -> Path:
    base = root / "train-clean-100"
    entries = [
        ("41", "12", "41_12_000001", "Factorized sharing works", 220.0, 0.30),
        ("42", "15", "42_15_000001", "Mel targets stay simple", 330.0, 0.33),
    ]
    for speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in entries:
        utterance_dir = base / speaker_id / chapter_id
        _write_wav(utterance_dir / f"{utterance_id}.wav", 24000, duration_s, frequency_hz)
        (utterance_dir / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def _build_split_specific_libritts(root: Path) -> Path:
    entries = [
        ("train-clean-100", "41", "12", "41_12_000001", "Seen speaker one", 220.0, 0.30),
        ("train-clean-100", "42", "15", "42_15_000001", "Seen speaker two", 330.0, 0.33),
        ("eval-heldout", "42", "15", "42_15_000002", "Held out same speaker", 280.0, 0.31),
    ]
    for split_name, speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in entries:
        utterance_dir = root / split_name / speaker_id / chapter_id
        _write_wav(utterance_dir / f"{utterance_id}.wav", 24000, duration_s, frequency_hz)
        (utterance_dir / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def test_librispeech_batch_loads_into_asr_batch(tmp_path: Path) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    dataset = LibriSpeechDataset(corpus_root, split="train-clean-100", sample_rate_hz=16000)
    batch = ASRCollator(GraphemeTokenizer())([dataset[0], dataset[1]])

    assert isinstance(batch, ASRBatch)
    assert batch.audio.shape[0] == 2
    assert batch.audio_lens.tolist() == sorted(batch.audio_lens.tolist(), reverse=True)
    assert batch.text_tokens.shape[0] == 2
    assert torch.all(batch.text_lens > 0)


def test_libritts_batch_loads_into_tts_batch(tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=24000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
    )
    batch = TTSCollator(GraphemeTokenizer())([dataset[0], dataset[1]])

    assert isinstance(batch, TTSBatch)
    assert batch.mel.shape[0] == 2
    assert batch.mel.shape[2] == 80
    assert batch.ref_audio is None
    assert batch.ref_mel is None


def test_asr_baseline_forward_shapes(tmp_path: Path) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    dataset = LibriSpeechDataset(corpus_root, split="train-clean-100", sample_rate_hz=16000)
    tokenizer = GraphemeTokenizer()
    batch = ASRCollator(tokenizer)([dataset[0], dataset[1]])
    model = ASRCTCModel(vocab_size=tokenizer.vocab_size, n_mels=80, hidden_dim=48, encoder_layers=1)

    output = model(batch.audio, batch.audio_lens)

    assert output["logits"].shape[0] == 2
    assert output["logits"].shape[2] == tokenizer.vocab_size
    assert output["logit_lens"].shape == batch.audio_lens.shape
    assert torch.all(output["logit_lens"] > 0)


def test_tts_baseline_forward_shapes(tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=24000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
    )
    tokenizer = GraphemeTokenizer()
    batch = TTSCollator(tokenizer)([dataset[0], dataset[1]])
    model = TTSMelModel(
        vocab_size=tokenizer.vocab_size,
        n_mels=80,
        hidden_dim=48,
        speaker_embedding_dim=16,
        use_reference_encoder=True,
    )

    output = model(
        text_tokens=batch.text_tokens,
        text_lens=batch.text_lens,
        mel_lens=batch.mel_lens,
        speaker_id=batch.speaker_id,
        ref_audio=batch.ref_audio,
        ref_mel=batch.ref_mel,
    )

    assert output["mel"].shape == batch.mel.shape


def test_libritts_uses_stable_speaker_ids_across_split_specific_datasets(tmp_path: Path) -> None:
    corpus_root = _build_split_specific_libritts(tmp_path / "libritts")
    train_dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=24000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
    )
    heldout_dataset = LibriTTSDataset(
        corpus_root,
        split="eval-heldout",
        sample_rate_hz=24000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
    )

    train_speaker_two = next(item.speaker_id for item in train_dataset if item.utterance_id == "42_15_000001")
    heldout_speaker_two = heldout_dataset[0].speaker_id

    assert train_speaker_two == heldout_speaker_two


def test_tts_baseline_generate_without_ground_truth_mel_lengths(tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    dataset = LibriTTSDataset(
        corpus_root,
        split="train-clean-100",
        sample_rate_hz=24000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
    )
    tokenizer = GraphemeTokenizer()
    batch = TTSCollator(tokenizer)([dataset[0], dataset[1]])
    model = TTSMelModel(
        vocab_size=tokenizer.vocab_size,
        n_mels=80,
        hidden_dim=48,
        speaker_embedding_dim=16,
        use_reference_encoder=True,
    )

    output = model.generate(
        text_tokens=batch.text_tokens,
        text_lens=batch.text_lens,
        speaker_id=batch.speaker_id,
        ref_audio=batch.ref_audio,
        ref_mel=batch.ref_mel,
    )

    assert output["mel"].shape[0] == batch.text_tokens.shape[0]
    assert output["mel"].shape[2] == 80
    assert torch.all(output["predicted_mel_lens"] > 0)


def test_tts_only_evaluate_reports_usable_metrics_and_saves_artifacts(tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_only_eval.pt"
    artifact_root = tmp_path / "tts_only_artifacts"

    train_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=tts_only",
            "data=libritts",
            "model=tts_mel",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            f"experiment.checkpoint_path={checkpoint_path}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert train_result.returncode == 0, train_result.stderr

    eval_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluate",
            "task=tts_only",
            "data=libritts",
            "model=tts_mel",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            f"experiment.checkpoint_path={checkpoint_path}",
            f"experiment.artifact_root={artifact_root}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert eval_result.returncode == 0, eval_result.stderr
    assert "tts_finite_output_rate:" in eval_result.stdout
    assert "tts_non_silent_rate:" in eval_result.stdout
    assert "tts_duration_ratio_median:" in eval_result.stdout
    assert "tts_collapsed_output_rate:" in eval_result.stdout
    assert "tts_asr_backend: debug_constant_blank_asr" in eval_result.stdout
    assert "tts_asr_wer:" in eval_result.stdout
    assert "tts_asr_cer:" in eval_result.stdout
    assert "tts_mel_ssim:" in eval_result.stdout
    assert "tts_waveform_pesq:" in eval_result.stdout
    assert "tts_stoi:" in eval_result.stdout
    assert "tts_estoi:" in eval_result.stdout
    assert "tts_mcd:" in eval_result.stdout
    assert any(path.suffix == ".wav" for path in artifact_root.rglob("*"))
    assert any(path.suffix == ".pt" for path in artifact_root.rglob("*"))


def test_tts_only_phasea_holdout_evaluation_uses_explicit_holdout_split(tmp_path: Path) -> None:
    corpus_root = _build_split_specific_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_only_phasea.pt"
    artifact_root = tmp_path / "tts_phasea_artifacts"

    train_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=tts_only",
            "data=libritts_phasea_clean100_holdout",
            "model=tts_mel",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            f"experiment.checkpoint_path={checkpoint_path}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert train_result.returncode == 0, train_result.stderr

    eval_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluate",
            "task=tts_only",
            "data=libritts_phasea_clean100_holdout",
            "model=tts_mel",
            "experiment=phasea_eval",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.dataset_root={corpus_root}",
            f"experiment.checkpoint_path={checkpoint_path}",
            f"experiment.artifact_root={artifact_root}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert eval_result.returncode == 0, eval_result.stderr
    manifest = json.loads((artifact_root / "manifest.json").read_text())
    assert {entry["utterance_id"] for entry in manifest} == {"42_15_000002"}


def test_tts_only_repair_train_and_evaluate_smoke_run(tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_repair_eval.pt"
    artifact_root = tmp_path / "tts_repair_artifacts"
    tiny_model_overrides = [
        "model.d_model=64",
        "model.ffn_dim=256",
        "model.num_heads=4",
        "model.encoder_layers=2",
        "model.decoder_layers=2",
        "model.speaker_embedding_dim=32",
        "model.num_speakers=64",
        "model.max_text_positions=128",
        "model.max_speech_positions=256",
        "data.max_mel_frames=256",
    ]

    train_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=tts_only",
            "data=libritts_repair",
            "model=tts_speecht5_repair",
            "experiment=phasea_tts_repair_u1",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "data.batch_size=2",
            "data.num_workers=0",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            f"experiment.checkpoint_path={checkpoint_path}",
            *tiny_model_overrides,
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert train_result.returncode == 0, train_result.stderr

    eval_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluate",
            "task=tts_only",
            "data=libritts_repair",
            "model=tts_speecht5_repair",
            "experiment=phasea_tts_repair_eval",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "data.batch_size=2",
            "data.num_workers=0",
            "experiment.tts_waveform_backend=griffin_lim",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            f"experiment.checkpoint_path={checkpoint_path}",
            f"experiment.artifact_root={artifact_root}",
            *tiny_model_overrides,
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert eval_result.returncode == 0, eval_result.stderr
    assert "tts_waveform_backend: griffin_lim" in eval_result.stdout
    assert "tts_asr_backend: debug_constant_blank_asr" in eval_result.stdout
    assert "tts_waveform_pesq:" in eval_result.stdout
    assert "tts_stoi:" in eval_result.stdout
    assert "tts_estoi:" in eval_result.stdout
    assert "tts_mcd:" in eval_result.stdout
    assert any(path.suffix == ".wav" for path in artifact_root.rglob("*"))


def test_tts_only_repair_u2_train_and_evaluate_smoke_run(tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_repair_u2_eval.pt"
    artifact_root = tmp_path / "tts_repair_u2_artifacts"
    tiny_model_overrides = [
        "model.d_model=64",
        "model.ffn_dim=256",
        "model.num_heads=4",
        "model.encoder_layers=2",
        "model.decoder_layers=2",
        "model.speaker_embedding_dim=32",
        "model.num_speakers=64",
        "model.max_text_positions=128",
        "model.max_speech_positions=256",
        "data.max_mel_frames=256",
    ]

    train_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=tts_only",
            "data=libritts_repair",
            "model=tts_speecht5_repair_u2",
            "experiment=phasea_tts_repair_u2",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "data.batch_size=2",
            "data.num_workers=0",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            f"experiment.checkpoint_path={checkpoint_path}",
            *tiny_model_overrides,
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert train_result.returncode == 0, train_result.stderr

    eval_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluate",
            "task=tts_only",
            "data=libritts_repair",
            "model=tts_speecht5_repair_u2",
            "experiment=phasea_tts_repair_u2_eval",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "data.batch_size=2",
            "data.num_workers=0",
            "experiment.tts_waveform_backend=griffin_lim",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            f"experiment.checkpoint_path={checkpoint_path}",
            f"experiment.artifact_root={artifact_root}",
            *tiny_model_overrides,
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert eval_result.returncode == 0, eval_result.stderr
    assert "teacher_forced_tts_asr_wer:" in eval_result.stdout
    assert "free_running_tts_asr_wer:" in eval_result.stdout
    assert "tts_waveform_backend: griffin_lim" in eval_result.stdout
    assert any(path.suffix == ".wav" for path in artifact_root.rglob("*"))


def test_asr_only_evaluate_reports_heldout_decode_metrics_and_saves_samples(tmp_path: Path) -> None:
    corpus_root = _build_split_specific_librispeech(tmp_path / "librispeech")
    checkpoint_path = tmp_path / "asr_only_eval.pt"
    artifact_root = tmp_path / "asr_only_artifacts"

    train_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=asr_only",
            "data=librispeech_phasea_clean100_devclean",
            "model=asr_ctc",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            f"experiment.checkpoint_path={checkpoint_path}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert train_result.returncode == 0, train_result.stderr

    eval_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluate",
            "task=asr_only",
            "data=librispeech_phasea_clean100_devclean",
            "model=asr_ctc",
            "experiment=phasea_eval",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            f"experiment.checkpoint_path={checkpoint_path}",
            f"experiment.artifact_root={artifact_root}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert eval_result.returncode == 0, eval_result.stderr
    assert "asr_blank_argmax_rate:" in eval_result.stdout
    assert "asr_blank_probability_mass:" in eval_result.stdout
    assert "asr_greedy_non_empty_rate:" in eval_result.stdout
    assert "asr_beam_non_empty_rate:" in eval_result.stdout
    assert "asr_beam_wer:" in eval_result.stdout
    assert "asr_beam_cer:" in eval_result.stdout
    assert (artifact_root / "decode_samples.json").exists()


def test_asr_only_train_smoke_run(tmp_path: Path) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=asr_only",
            "data=librispeech",
            "model=asr_ctc",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "task: asr_only" in result.stdout
    assert "completed_steps: 2" in result.stdout


def test_asr_only_train_emits_live_progress_lines(tmp_path: Path) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=asr_only",
            "data=librispeech",
            "model=asr_ctc",
            "runtime=single_gpu",
            "trainer=smoke",
            "trainer.log_every_n_steps=1",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "train/start task=asr_only" in result.stdout
    assert "train/step task=asr_only step=1/2" in result.stdout
    assert "loss=" in result.stdout


def test_tts_only_train_smoke_run(tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=tts_only",
            "data=libritts",
            "model=tts_mel",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "task: tts_only" in result.stdout
    assert "completed_steps: 2" in result.stdout


def test_tts_only_train_emits_live_progress_lines(tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=tts_only",
            "data=libritts",
            "model=tts_mel",
            "runtime=single_gpu",
            "trainer=smoke",
            "trainer.log_every_n_steps=1",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "train/start task=tts_only" in result.stdout
    assert "train/step task=tts_only step=1/2" in result.stdout
    assert "loss=" in result.stdout


def test_asr_only_train_writes_progress_log_file_when_env_is_set(tmp_path: Path) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    progress_log = tmp_path / "asr_progress.log"
    env = dict(os.environ)
    env["TRAIN_PROGRESS_LOG"] = str(progress_log)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=asr_only",
            "data=librispeech",
            "model=asr_ctc",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    logged = progress_log.read_text()
    assert "train/start task=asr_only" in logged
    assert "train/step task=asr_only step=1/2" in logged


def test_asr_only_can_resume_from_checkpoint(tmp_path: Path) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    checkpoint_path = tmp_path / "asr_resume.pt"

    first_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=asr_only",
            "data=librispeech",
            "model=asr_ctc",
            "runtime=single_gpu",
            "trainer=smoke",
            "trainer.max_steps=1",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            f"experiment.checkpoint_path={checkpoint_path}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert first_result.returncode == 0, first_result.stderr
    assert "completed_steps: 1.0" in first_result.stdout

    second_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=asr_only",
            "data=librispeech",
            "model=asr_ctc",
            "runtime=single_gpu",
            "trainer=smoke",
            "trainer.max_steps=1",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            "experiment.resume_from_checkpoint=true",
            f"experiment.checkpoint_path={checkpoint_path}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert second_result.returncode == 0, second_result.stderr
    assert "completed_steps: 2.0" in second_result.stdout


def test_tts_only_can_resume_from_checkpoint(tmp_path: Path) -> None:
    corpus_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "tts_resume.pt"

    first_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=tts_only",
            "data=libritts",
            "model=tts_mel",
            "runtime=single_gpu",
            "trainer=smoke",
            "trainer.max_steps=1",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            f"experiment.checkpoint_path={checkpoint_path}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert first_result.returncode == 0, first_result.stderr
    assert "completed_steps: 1.0" in first_result.stdout

    second_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=tts_only",
            "data=libritts",
            "model=tts_mel",
            "runtime=single_gpu",
            "trainer=smoke",
            "trainer.max_steps=1",
            "logging=disabled",
            f"data.dataset_root={corpus_root}",
            "data.split=train-clean-100",
            "experiment.resume_from_checkpoint=true",
            f"experiment.checkpoint_path={checkpoint_path}",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert second_result.returncode == 0, second_result.stderr
    assert "completed_steps: 2.0" in second_result.stdout


def test_tts_phasea_training_excludes_holdout_manifest_utterances(tmp_path: Path) -> None:
    corpus_root = _build_split_specific_libritts(tmp_path / "libritts")
    manifest_path = tmp_path / "holdout.tsv"
    manifest_path.write_text(
        "utterance_id\tspeaker_id\tchapter_id\tsource_split\tdest_split\n"
        "42_15_000001\t42\t15\ttrain-clean-100\teval-heldout\n"
    )

    cfg = OmegaConf.create(
        {
            "task": {"name": "tts_only"},
            "data": {
                "dataset_root": str(corpus_root),
                "split": "train-clean-100",
                "eval_split": "eval-heldout",
                "sample_rate_hz": 24000,
                "n_fft": 1024,
                "hop_length": 256,
                "win_length": 1024,
                "n_mels": 80,
                "reference_mode": "none",
                "batch_size": 2,
                "num_workers": 0,
                "holdout_manifest": str(manifest_path),
            },
            "model": {
                "name": "tts_mel",
                "n_mels": 80,
                "hidden_dim": 48,
                "encoder_layers": 1,
                "num_speakers": 64,
                "speaker_embedding_dim": 16,
                "use_reference_encoder": True,
            },
        }
    )

    task = TTSTask(cfg)
    train_dataset = task.build_dataset()
    eval_dataset = task.build_dataset(split_override="eval-heldout")

    assert {item.utterance_id for item in train_dataset} == {"41_12_000001"}
    assert {item.utterance_id for item in eval_dataset} == {"42_15_000002"}
