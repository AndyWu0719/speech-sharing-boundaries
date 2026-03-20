import os
import math
import json
import struct
import subprocess
import sys
import wave
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import torch

from src.data.collators import TTSCollator, collate_asr_with_metadata
from src.data.librispeech import LibriSpeechDataset
from src.data.libritts import LibriTTSDataset
from src.data.tokenizer import GraphemeTokenizer
from src.losses.factorization import compute_factorization_losses
from src.models.unified.factorized_share import FactorizedShareModel
from src.probes.features import speaker_leakage_gap
from src.probes.train_probe import evaluate_nearest_centroid_probe, fit_nearest_centroid_probe
from src.tasks.unified_task import (
    UnifiedTask,
    apply_shared_grad_scale,
    resolve_asr_ctc_loss_weight,
    resolve_shared_grad_scale,
    resolve_staged_speaker_loss_weights,
    set_random_seed,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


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
    entries = [
        ("19", "198", "19-198-0000", "Shared content", 180.0, 0.35),
        ("20", "199", "20-199-0000", "Different speaker", 250.0, 0.38),
    ]
    for speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in entries:
        split_dir = root / "train-clean-100" / speaker_id / chapter_id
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
        ("train-clean-100", "41", "12", "41_12_000001", "Train speaker one", 220.0, 0.30),
        ("train-clean-100", "42", "15", "42_15_000001", "Train speaker two", 330.0, 0.33),
        ("eval-heldout", "42", "15", "42_15_000002", "Held out same speaker", 280.0, 0.31),
    ]
    for split_name, speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in entries:
        utterance_dir = root / split_name / speaker_id / chapter_id
        _write_wav(utterance_dir / f"{utterance_id}.wav", 24000, duration_s, frequency_hz)
        (utterance_dir / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def _build_multi_split_librispeech(root: Path) -> Path:
    entries = [
        ("train-clean-100", "19", "198", "19-198-0000", "Shared content", 180.0, 0.35),
        ("train-clean-360", "20", "199", "20-199-0000", "More shared content", 250.0, 0.38),
        ("dev-clean", "21", "200", "21-200-0000", "Held out decode", 260.0, 0.31),
    ]
    for split_name, speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in entries:
        split_dir = root / split_name / speaker_id / chapter_id
        transcript_path = split_dir / f"{speaker_id}-{chapter_id}.trans.txt"
        _write_wav(split_dir / f"{utterance_id}.wav", 16000, duration_s, frequency_hz)
        transcript_path.write_text(f"{utterance_id} {text}\n")
    return root


def _build_multi_split_libritts(root: Path) -> Path:
    entries = [
        ("train-clean-100", "41", "12", "41_12_000001", "Factorized sharing works", 220.0, 0.30),
        ("train-clean-360", "42", "15", "42_15_000001", "Mel targets stay simple", 330.0, 0.33),
    ]
    for split_name, speaker_id, chapter_id, utterance_id, text, frequency_hz, duration_s in entries:
        utterance_dir = root / split_name / speaker_id / chapter_id
        _write_wav(utterance_dir / f"{utterance_id}.wav", 24000, duration_s, frequency_hz)
        (utterance_dir / f"{utterance_id}.normalized.txt").write_text(text)
    return root


def _build_manifest_only_libritts(root: Path) -> Path:
    utterance_dir = root / "train-other-500" / "41" / "12"
    utterance_id = "41_12_000001_000000"
    _write_wav(utterance_dir / f"{utterance_id}.wav", 24000, 0.30, 220.0)
    (utterance_dir / "41_12.trans.tsv").write_text(
        f"{utterance_id}\tOriginal text\tNormalized text\n"
    )
    return root


def _canonical_tiny_overrides(task_name: str, model_name: str) -> list[str]:
    return [
        f"task={task_name}",
        "data=unified_librispeech_libritts",
        f"model={model_name}",
        "experiment=unified_canonical_ablation",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "trainer.max_steps=0",
        "model.d_model=48",
        "model.ffn_dim=192",
        "model.num_heads=4",
        "model.encoder_layers=4",
        "model.decoder_layers=3",
        "model.num_speakers=64",
        "model.speaker_embedding_dim=24",
        "model.max_text_positions=64",
        "model.max_speech_positions=128",
    ]


def _canonical_cli_smoke_overrides(
    task_name: str,
    model_name: str,
    *,
    asr_root: Path,
    tts_root: Path,
) -> list[str]:
    return [
        override
        for override in _canonical_tiny_overrides(task_name, model_name)
        if override != "trainer.max_steps=0"
    ] + [
        "trainer=smoke",
        f"data.asr.dataset_root={asr_root}",
        "data.asr.split=train-clean-100",
        f"data.tts.dataset_root={tts_root}",
        "data.tts.split=train-clean-100",
    ]


def _run_cli(module_name: str, *overrides: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module_name, *overrides],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_factorized_model_exposes_probeable_zc_and_za(tmp_path: Path) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    dataset = LibriSpeechDataset(corpus_root, split="train-clean-100", sample_rate_hz=16000)
    tokenizer = GraphemeTokenizer()
    collated = collate_asr_with_metadata([dataset[0], dataset[1]], tokenizer)
    model = FactorizedShareModel(
        vocab_size=tokenizer.vocab_size,
        sample_rate_hz=16000,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=80,
        hidden_dim=48,
        encoder_layers=1,
        acoustic_dim=24,
        num_speakers=8,
        speaker_embedding_dim=12,
        tts_condition_injection="decoder_input",
    )

    output = model.forward_asr(collated.batch)
    z_c_features = output["z_c"].mean(dim=1).detach()
    z_a_features = output["z_a"].detach()
    speaker_ids = collated.metadata.speaker_id

    z_c_probe = fit_nearest_centroid_probe(z_c_features, speaker_ids)
    z_a_probe = fit_nearest_centroid_probe(z_a_features, speaker_ids)
    z_c_metrics = evaluate_nearest_centroid_probe(z_c_probe, z_c_features, speaker_ids)
    z_a_metrics = evaluate_nearest_centroid_probe(z_a_probe, z_a_features, speaker_ids)

    assert z_c_features.shape[0] == 2
    assert z_a_features.shape[0] == 2
    assert speaker_leakage_gap(z_c_metrics["accuracy"], z_a_metrics["accuracy"]) >= 0.0


def test_set_random_seed_replays_torch_random_sequence() -> None:
    set_random_seed(1234)
    first = torch.rand(4)
    set_random_seed(1234)
    second = torch.rand(4)
    set_random_seed(1235)
    third = torch.rand(4)

    assert torch.equal(first, second)
    assert not torch.equal(first, third)


def test_apply_shared_grad_scale_only_touches_shared_factorized_path() -> None:
    tokenizer = GraphemeTokenizer()
    model = FactorizedShareModel(
        vocab_size=tokenizer.vocab_size,
        sample_rate_hz=16000,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=80,
        hidden_dim=32,
        encoder_layers=1,
        acoustic_dim=16,
        num_speakers=8,
        speaker_embedding_dim=8,
        tts_condition_injection="decoder_input",
        grl_scale=2.0,
    )

    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)

    apply_shared_grad_scale(model, shared_grad_scale=0.25)

    assert torch.allclose(model.speech_projection.weight.grad, torch.full_like(model.speech_projection.weight.grad, 0.25))
    assert torch.allclose(model.shared_trunk.weight_ih_l0.grad, torch.full_like(model.shared_trunk.weight_ih_l0.grad, 0.25))
    assert torch.allclose(model.acoustic_projection.weight.grad, torch.ones_like(model.acoustic_projection.weight.grad))
    assert torch.allclose(model.za_speaker_head.weight.grad, torch.ones_like(model.za_speaker_head.weight.grad))


def test_resolve_shared_grad_scale_prefers_staged_experiment_value() -> None:
    cfg = OmegaConf.create(
        {
            "trainer": {"shared_grad_scale": 0.7},
            "experiment": {"staged_shared_grad_scale": 0.1},
        }
    )

    assert resolve_shared_grad_scale(cfg) == 0.1


def test_compute_factorization_losses_supports_independent_staged_speaker_weights() -> None:
    zc_speaker_logits = torch.tensor([[2.0, -1.0], [-0.5, 1.5]], dtype=torch.float32)
    za_speaker_logits = torch.tensor([[0.5, -0.25], [1.5, -0.75]], dtype=torch.float32)
    speaker_id = torch.tensor([0, 1], dtype=torch.long)
    audio = torch.tensor([[0.0, 1.0, -1.0], [0.0, -1.0, 1.0]], dtype=torch.float32)
    audio_lens = torch.tensor([3, 3], dtype=torch.long)

    losses = compute_factorization_losses(
        zc_speaker_logits=zc_speaker_logits,
        za_speaker_logits=za_speaker_logits,
        f0_prediction=None,
        energy_prediction=None,
        speaker_id=speaker_id,
        audio=audio,
        audio_lens=audio_lens,
        sample_rate_hz=16000,
        zc_speaker_adv_loss_weight=0.5,
        za_speaker_cls_loss_weight=1.5,
        f0_loss_weight=0.01,
        energy_loss_weight=0.01,
    )

    expected_adv = torch.nn.functional.cross_entropy(zc_speaker_logits, speaker_id) * 0.5
    expected_cls = torch.nn.functional.cross_entropy(za_speaker_logits, speaker_id) * 1.5

    assert torch.isclose(losses["speaker_adv"], expected_adv)
    assert torch.isclose(losses["speaker_cls"], expected_cls)


def test_resolve_staged_speaker_loss_weights_linearly_interpolates_endpoints() -> None:
    cfg = OmegaConf.create(
        {
            "model": {"speaker_loss_weight": 0.1},
            "experiment": {
                "zc_speaker_adv_loss_weight": 1.0,
                "za_speaker_cls_loss_weight": 1.0,
                "zc_speaker_adv_loss_weight_end": 0.5,
                "za_speaker_cls_loss_weight_end": 1.5,
            },
        }
    )

    start_adv, start_cls = resolve_staged_speaker_loss_weights(cfg, step_index=0, max_steps=5)
    mid_adv, mid_cls = resolve_staged_speaker_loss_weights(cfg, step_index=2, max_steps=5)
    end_adv, end_cls = resolve_staged_speaker_loss_weights(cfg, step_index=4, max_steps=5)

    assert start_adv == 0.1
    assert start_cls == 0.1
    assert torch.isclose(torch.tensor(mid_adv), torch.tensor(0.075))
    assert torch.isclose(torch.tensor(mid_cls), torch.tensor(0.125))
    assert torch.isclose(torch.tensor(end_adv), torch.tensor(0.05))
    assert torch.isclose(torch.tensor(end_cls), torch.tensor(0.15))


def test_resolve_asr_ctc_loss_weight_defaults_and_reads_override() -> None:
    default_cfg = OmegaConf.create({"experiment": {}})
    override_cfg = OmegaConf.create({"experiment": {"asr_ctc_loss_weight": 1.25}})

    assert resolve_asr_ctc_loss_weight(default_cfg) == 1.0
    assert resolve_asr_ctc_loss_weight(override_cfg) == 1.25


def test_unified_task_supports_ratio_schedule_for_asr_extension() -> None:
    cfg = OmegaConf.create(
        {
            "seed": 1337,
            "task": {"name": "unified_factorized"},
            "data": {
                "asr": {"dataset_root": "/tmp/asr", "split": "train-clean-100", "sample_rate_hz": 16000, "n_mels": 80},
                "tts": {"dataset_root": "/tmp/tts", "split": "train-clean-100", "sample_rate_hz": 24000, "n_fft": 1024, "hop_length": 256, "win_length": 1024, "n_mels": 80},
            },
            "model": {
                "name": "unified_factorized",
                "hidden_dim": 64,
                "encoder_layers": 1,
                "num_speakers": 512,
                "speaker_embedding_dim": 16,
                "tts_condition_injection": "decoder_input",
                "acoustic_dim": 24,
                "grl_scale": 2.0,
            },
            "trainer": {"max_steps": 2},
            "experiment": {"multitask_sampling": "ratio", "asr_steps_per_cycle": 3, "tts_steps_per_cycle": 1},
        }
    )

    task = UnifiedTask(cfg)

    assert task._schedule() == ["asr", "asr", "asr", "tts"]


def test_canonical_full_share_supports_one_asr_batch_forward(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")
    cfg = compose_config(
        *_canonical_tiny_overrides("unified_full_share", "unified_full_share_300m"),
        f"data.asr.dataset_root={asr_root}",
        "data.asr.split=train-clean-100",
        f"data.tts.dataset_root={tts_root}",
        "data.tts.split=train-clean-100",
    )

    task = UnifiedTask(cfg)
    model = task.build_model()
    loader, _ = task.build_asr_dataloader(shuffle=False)
    collated = next(iter(loader))
    output = model.forward_asr(collated.batch)

    assert output["logits"].shape[0] == 2
    assert output["logit_lens"].shape == (2,)


def test_canonical_factorized_content_only_supports_one_tts_batch_forward(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")
    cfg = compose_config(
        *_canonical_tiny_overrides("unified_factorized_content_only", "unified_factorized_content_only_300m"),
        f"data.asr.dataset_root={asr_root}",
        "data.asr.split=train-clean-100",
        f"data.tts.dataset_root={tts_root}",
        "data.tts.split=train-clean-100",
    )

    task = UnifiedTask(cfg)
    model = task.build_model()
    loader, _ = task.build_tts_dataloader(shuffle=False)
    batch = next(iter(loader))
    output = model.forward_tts(batch)

    assert output["mel"].shape[0] == 2
    assert output["mel"].shape[2] == 80
    assert "z_a" in output


def test_unified_task_train_summary_emits_optional_canonical_metadata_only_for_canonical_rows(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")

    canonical_cfg = compose_config(
        *_canonical_tiny_overrides("unified_factorized_content_only", "unified_factorized_content_only_300m"),
        f"data.asr.dataset_root={asr_root}",
        "data.asr.split=train-clean-100",
        f"data.tts.dataset_root={tts_root}",
        "data.tts.split=train-clean-100",
    )
    canonical_summary = UnifiedTask(canonical_cfg).run_train(max_steps=0)

    assert canonical_summary["canonical_row_name"] == "unified_factorized_content_only"
    assert canonical_summary["canonical_sharing_regime"] == "factorized_content_only"
    assert canonical_summary["canonical_total_parameter_count"] > 0
    assert canonical_summary["canonical_shared_parameter_count"] > 0
    assert canonical_summary["canonical_private_parameter_count"] > 0
    assert canonical_summary["canonical_has_za"] is True

    legacy_cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_libritts",
        "model=unified_factorized",
        "experiment=unified_alternating",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "trainer.max_steps=0",
        "model.hidden_dim=48",
        "model.encoder_layers=1",
        "model.num_speakers=64",
        "model.speaker_embedding_dim=24",
        "model.acoustic_dim=16",
        f"data.asr.dataset_root={asr_root}",
        "data.asr.split=train-clean-100",
        f"data.tts.dataset_root={tts_root}",
        "data.tts.split=train-clean-100",
    )
    legacy_summary = UnifiedTask(legacy_cfg).run_train(max_steps=0)

    assert "canonical_row_name" not in legacy_summary
    assert "canonical_sharing_regime" not in legacy_summary
    assert "canonical_total_parameter_count" not in legacy_summary
    assert "canonical_shared_parameter_count" not in legacy_summary
    assert "canonical_private_parameter_count" not in legacy_summary
    assert "canonical_has_za" not in legacy_summary


def test_unified_full_share_train_smoke_run(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_full_share",
            "data=unified_librispeech_libritts",
            "model=unified_full_share",
            "experiment=unified_alternating",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "task: unified_full_share" in result.stdout
    assert "completed_steps: 2" in result.stdout


def test_unified_shared_trunk_train_smoke_run(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_shared_trunk",
            "data=unified_librispeech_libritts",
            "model=unified_shared_trunk",
            "experiment=unified_alternating",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "task: unified_shared_trunk" in result.stdout
    assert "completed_steps: 2" in result.stdout


def test_unified_shared_trunk_train_emits_live_progress_lines(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_shared_trunk",
            "data=unified_librispeech_libritts",
            "model=unified_shared_trunk",
            "experiment=unified_alternating",
            "runtime=single_gpu",
            "trainer=smoke",
            "trainer.log_every_n_steps=1",
            "logging=disabled",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "train/start task=unified_shared_trunk" in result.stdout
    assert "train/step task=unified_shared_trunk step=1/2" in result.stdout
    assert "step_type=" in result.stdout
    assert "loss=" in result.stdout


def test_unified_shared_trunk_rank0_writes_progress_log_file_when_env_is_set(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")
    progress_log = tmp_path / "unified_progress.log"
    env = dict(os.environ)
    env["TRAIN_PROGRESS_LOG"] = str(progress_log)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_shared_trunk",
            "data=unified_librispeech_libritts",
            "model=unified_shared_trunk",
            "experiment=unified_alternating",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    logged = progress_log.read_text()
    assert "train/start task=unified_shared_trunk" in logged
    assert "train/step task=unified_shared_trunk step=1/2" in logged


def test_unified_factorized_train_smoke_run(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_factorized",
            "data=unified_librispeech_libritts",
            "model=unified_factorized",
            "experiment=unified_alternating",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "task: unified_factorized" in result.stdout
    assert "completed_steps: 2" in result.stdout


def test_canonical_full_share_train_smoke_run_emits_canonical_metadata(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_full_share",
            "data=unified_librispeech_libritts",
            "model=unified_full_share_300m",
            "experiment=unified_canonical_ablation",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "model.d_model=48",
            "model.ffn_dim=192",
            "model.num_heads=4",
            "model.encoder_layers=4",
            "model.decoder_layers=3",
            "model.num_speakers=64",
            "model.speaker_embedding_dim=24",
            "model.max_text_positions=64",
            "model.max_speech_positions=128",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "task: unified_full_share" in result.stdout
    assert "completed_steps: 2" in result.stdout
    assert "canonical_row_name: unified_full_share" in result.stdout
    assert "canonical_sharing_regime: full_share" in result.stdout
    assert "canonical_total_parameter_count:" in result.stdout
    assert "canonical_shared_parameter_count:" in result.stdout
    assert "canonical_private_parameter_count:" in result.stdout
    assert "canonical_has_za: False" in result.stdout


def test_canonical_shared_trunk_train_smoke_run_emits_canonical_metadata(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_shared_trunk",
            "data=unified_librispeech_libritts",
            "model=unified_shared_trunk_300m",
            "experiment=unified_canonical_ablation",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "model.d_model=48",
            "model.ffn_dim=192",
            "model.num_heads=4",
            "model.encoder_layers=4",
            "model.decoder_layers=3",
            "model.num_speakers=64",
            "model.speaker_embedding_dim=24",
            "model.max_text_positions=64",
            "model.max_speech_positions=128",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "task: unified_shared_trunk" in result.stdout
    assert "completed_steps: 2" in result.stdout
    assert "canonical_row_name: unified_shared_trunk" in result.stdout
    assert "canonical_sharing_regime: shared_trunk" in result.stdout
    assert "canonical_total_parameter_count:" in result.stdout
    assert "canonical_shared_parameter_count:" in result.stdout
    assert "canonical_private_parameter_count:" in result.stdout
    assert "canonical_has_za: False" in result.stdout


def test_canonical_factorized_content_only_train_smoke_run_emits_canonical_metadata(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_factorized_content_only",
            "data=unified_librispeech_libritts",
            "model=unified_factorized_content_only_300m",
            "experiment=unified_canonical_ablation",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "model.d_model=48",
            "model.ffn_dim=192",
            "model.num_heads=4",
            "model.encoder_layers=4",
            "model.decoder_layers=3",
            "model.num_speakers=64",
            "model.speaker_embedding_dim=24",
            "model.max_text_positions=64",
            "model.max_speech_positions=128",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "task: unified_factorized_content_only" in result.stdout
    assert "completed_steps: 2" in result.stdout
    assert "canonical_row_name: unified_factorized_content_only" in result.stdout
    assert "canonical_sharing_regime: factorized_content_only" in result.stdout
    assert "canonical_total_parameter_count:" in result.stdout
    assert "canonical_shared_parameter_count:" in result.stdout
    assert "canonical_private_parameter_count:" in result.stdout
    assert "canonical_has_za: True" in result.stdout


@pytest.mark.parametrize(
    ("task_name", "model_name", "sharing_regime", "expected_has_za"),
    [
        ("unified_full_share", "unified_full_share_300m", "full_share", False),
        ("unified_shared_trunk", "unified_shared_trunk_300m", "shared_trunk", False),
        (
            "unified_factorized_content_only",
            "unified_factorized_content_only_300m",
            "factorized_content_only",
            True,
        ),
    ],
)
def test_canonical_checkpoint_backed_evaluate_and_probe_smoke_emit_canonical_metadata(
    tmp_path: Path,
    task_name: str,
    model_name: str,
    sharing_regime: str,
    expected_has_za: bool,
) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / f"{task_name}_librispeech")
    tts_root = _build_tiny_libritts(tmp_path / f"{task_name}_libritts")
    checkpoint_path = tmp_path / f"{model_name}.pt"
    artifact_root = tmp_path / f"{model_name}_artifacts"
    smoke_overrides = _canonical_cli_smoke_overrides(
        task_name,
        model_name,
        asr_root=asr_root,
        tts_root=tts_root,
    )

    train_result = _run_cli(
        "src.train",
        *smoke_overrides,
        f"experiment.checkpoint_path={checkpoint_path}",
    )

    assert train_result.returncode == 0, train_result.stderr
    assert checkpoint_path.exists()

    eval_result = _run_cli(
        "src.evaluate",
        *smoke_overrides,
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
        "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
    )
    probe_result = _run_cli(
        "src.probe",
        *smoke_overrides,
        f"experiment.checkpoint_path={checkpoint_path}",
    )

    assert eval_result.returncode == 0, eval_result.stderr
    assert probe_result.returncode == 0, probe_result.stderr

    for summary in (eval_result.stdout, probe_result.stdout):
        assert f"canonical_row_name: {task_name}" in summary
        assert f"canonical_sharing_regime: {sharing_regime}" in summary
        assert "canonical_total_parameter_count:" in summary
        assert "canonical_shared_parameter_count:" in summary
        assert "canonical_private_parameter_count:" in summary
        assert f"canonical_has_za: {expected_has_za}" in summary


def test_unified_datasets_support_multiple_training_splits(tmp_path: Path) -> None:
    asr_root = _build_multi_split_librispeech(tmp_path / "librispeech")
    tts_root = _build_multi_split_libritts(tmp_path / "libritts")

    asr_dataset = LibriSpeechDataset(
        asr_root,
        split=["train-clean-100", "train-clean-360"],
        sample_rate_hz=16000,
    )
    tts_dataset = LibriTTSDataset(
        tts_root,
        split=["train-clean-100", "train-clean-360"],
        sample_rate_hz=24000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
    )

    assert len(asr_dataset) == 2
    assert len(tts_dataset) == 2


def test_unified_datasets_can_cap_speaker_count_for_checkpoint_compatibility(tmp_path: Path) -> None:
    asr_root = _build_multi_split_librispeech(tmp_path / "librispeech")
    tts_root = _build_multi_split_libritts(tmp_path / "libritts")

    asr_dataset = LibriSpeechDataset(
        asr_root,
        split=["train-clean-100", "train-clean-360"],
        sample_rate_hz=16000,
        max_speakers=1,
    )
    tts_dataset = LibriTTSDataset(
        tts_root,
        split=["train-clean-100", "train-clean-360"],
        sample_rate_hz=24000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        max_speakers=1,
    )

    assert len(asr_dataset) == 1
    assert len(tts_dataset) == 1
    assert len(asr_dataset.speaker_to_id) == 1
    assert len(tts_dataset.speaker_to_id) == 1


def test_libritts_dataset_falls_back_to_chapter_manifest_text(tmp_path: Path) -> None:
    tts_root = _build_manifest_only_libritts(tmp_path / "libritts")

    dataset = LibriTTSDataset(
        tts_root,
        split="train-other-500",
        sample_rate_hz=24000,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
    )

    assert len(dataset) == 1
    assert dataset[0].text == "Normalized text"


def test_unified_evaluate_reports_ctc_decode_diagnostics(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "factorized_eval.pt"

    train_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_factorized",
            "data=unified_librispeech_libritts",
            "model=unified_factorized",
            "experiment=unified_staged",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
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
            "task=unified_factorized",
            "data=unified_librispeech_libritts",
            "model=unified_factorized",
            "experiment=unified_staged",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
            f"experiment.checkpoint_path={checkpoint_path}",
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


def test_unified_shared_trunk_evaluate_reports_tts_usable_metrics_and_saves_artifacts(tmp_path: Path) -> None:
    asr_root = _build_tiny_librispeech(tmp_path / "librispeech")
    tts_root = _build_tiny_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "shared_trunk_eval.pt"
    artifact_root = tmp_path / "shared_trunk_artifacts"

    train_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_shared_trunk",
            "data=unified_librispeech_libritts",
            "model=unified_shared_trunk",
            "experiment=unified_staged",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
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
            "task=unified_shared_trunk",
            "data=unified_librispeech_libritts",
            "model=unified_shared_trunk",
            "experiment=unified_staged",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.asr.dataset_root={asr_root}",
            "data.asr.split=train-clean-100",
            f"data.tts.dataset_root={tts_root}",
            "data.tts.split=train-clean-100",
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
    assert "asr_beam_non_empty_rate:" in eval_result.stdout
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


def test_unified_shared_trunk_phasea_holdout_evaluation_uses_explicit_tts_eval_split(tmp_path: Path) -> None:
    asr_root = _build_multi_split_librispeech(tmp_path / "librispeech")
    tts_root = _build_split_specific_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "shared_trunk_phasea.pt"
    artifact_root = tmp_path / "shared_trunk_phasea_artifacts"

    train_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_shared_trunk",
            "data=unified_phasea_clean100_holdout",
            "model=unified_shared_trunk",
            "experiment=unified_staged",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.asr.dataset_root={asr_root}",
            f"data.tts.dataset_root={tts_root}",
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
            "task=unified_shared_trunk",
            "data=unified_phasea_clean100_holdout",
            "model=unified_shared_trunk",
            "experiment=phasea_eval",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.asr.dataset_root={asr_root}",
            f"data.tts.dataset_root={tts_root}",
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


def test_unified_shared_trunk_phasea_fast_tts_eval_skips_asr_metrics_and_artifacts(tmp_path: Path) -> None:
    asr_root = _build_multi_split_librispeech(tmp_path / "librispeech")
    tts_root = _build_split_specific_libritts(tmp_path / "libritts")
    checkpoint_path = tmp_path / "shared_trunk_fast_tts.pt"
    artifact_root = tmp_path / "shared_trunk_fast_tts_artifacts"

    train_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=unified_shared_trunk",
            "data=unified_phasea_clean100_holdout",
            "model=unified_shared_trunk",
            "experiment=unified_staged",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            f"data.asr.dataset_root={asr_root}",
            f"data.tts.dataset_root={tts_root}",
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
            "task=unified_shared_trunk",
            "data=unified_phasea_clean100_holdout",
            "model=unified_shared_trunk",
            "experiment=phasea_eval_fast_tts",
            "runtime=single_gpu",
            "trainer=smoke",
            "logging=disabled",
            "+experiment.tts_intelligibility_backend=debug_constant_blank_asr",
            f"data.asr.dataset_root={asr_root}",
            f"data.tts.dataset_root={tts_root}",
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
    assert "tts_asr_wer:" in eval_result.stdout
    assert "tts_eval_profile: fast" in eval_result.stdout
    assert "tts_waveform_pesq:" not in eval_result.stdout
    assert "tts_mcd:" not in eval_result.stdout
    assert "asr_blank_argmax_rate:" not in eval_result.stdout
    assert "asr_beam_non_empty_rate:" not in eval_result.stdout
    assert "asr_beam_wer:" not in eval_result.stdout
    assert "tts_artifact_count: 0.0" in eval_result.stdout
    assert not artifact_root.exists()


def test_unified_tts_path_respects_frozen_tts_contract(tmp_path: Path) -> None:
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

    assert batch.mel.shape[2] == 80
    assert batch.ref_audio is None
    assert batch.ref_mel is None
