from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from src.data.tokenizer import GraphemeTokenizer
from src.tasks.asr_task import ASRTask
from src.models.baselines.asr_ctc import ASRCTCModel
from src.models.registry import get_model_spec
from src.models.baselines.tts_mel import TTSMelModel
from src.models.unified.shared_trunk import SharedTrunkModel
from src.probe import run as run_probe_entrypoint
from src.tasks.tts_task import TTSTask
from src.tasks.registry import get_task_spec
from src.tasks.runner import build_task_runner
from src.tasks.unified_task import UnifiedTask
from src.train import run as run_train_entrypoint
from src.evaluate import run as run_evaluate_entrypoint


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
TASKS = [
    "asr_only",
    "tts_only",
    "unified_full_share",
    "unified_shared_trunk",
    "unified_factorized",
    "unified_speecht5_u1_factorized",
    "unified_speecht5_u3_full_share",
    "unified_speecht5_u_full",
]
CANONICAL_MODEL_LEAVES = [
    "unified_full_share_300m",
    "unified_shared_trunk_300m",
    "unified_factorized_content_only_300m",
]
CANONICAL_TASK_MODEL_PAIRS = [
    ("unified_full_share", "unified_full_share_300m"),
    ("unified_shared_trunk", "unified_shared_trunk_300m"),
    ("unified_factorized_content_only", "unified_factorized_content_only_300m"),
]
RUNTIME_CONTRACTS = [
    ("asr_only", "librispeech", "asr_ctc", None, ASRTask),
    ("tts_only", "libritts", "tts_mel", None, TTSTask),
    (
        "unified_full_share",
        "unified_librispeech_libritts",
        "unified_full_share_300m",
        "unified_canonical_ablation",
        UnifiedTask,
    ),
    (
        "unified_shared_trunk",
        "unified_librispeech_libritts",
        "unified_shared_trunk_300m",
        "unified_canonical_ablation",
        UnifiedTask,
    ),
    ("unified_shared_trunk", "unified_librispeech_libritts", "unified_shared_trunk", "unified_alternating", UnifiedTask),
    ("unified_factorized", "unified_librispeech_libritts", "unified_factorized", "unified_alternating", UnifiedTask),
    (
        "unified_factorized_content_only",
        "unified_librispeech_libritts",
        "unified_factorized_content_only_300m",
        "unified_canonical_ablation",
        UnifiedTask,
    ),
    (
        "unified_speecht5_u1_factorized",
        "unified_phasea_clean100_holdout_a1_aligned",
        "unified_speecht5_u1_factorized",
        "phasea_unified_speecht5_u1_factorized",
        UnifiedTask,
    ),
    (
        "unified_speecht5_u3_full_share",
        "unified_phasea_clean100_holdout_a1_aligned_u3",
        "unified_speecht5_u3_full_share",
        "phasea_unified_speecht5_u3_full_share",
        UnifiedTask,
    ),
    (
        "unified_speecht5_u_full",
        "unified_phasea_clean100_holdout_a1_aligned",
        "unified_speecht5_u_full",
        "phasea_unified_speecht5_u_full",
        UnifiedTask,
    ),
]


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def test_root_hydra_groups_are_present() -> None:
    cfg = compose_config()

    for key in ("task", "data", "model", "trainer", "logging", "runtime", "experiment"):
        assert key in cfg


def test_each_v1_task_composes() -> None:
    for task_name in TASKS:
        cfg = compose_config(f"task={task_name}")
        assert cfg.task.name == task_name


def test_asr_baseline_leaves_compose_with_asr_task() -> None:
    cfg = compose_config("task=asr_only", "data=librispeech", "model=asr_ctc")

    assert cfg.data.dataset_name == "librispeech"
    assert cfg.model.name == "asr_ctc"


def test_asr_speecht5_warmstart_a1_leaves_compose_with_asr_task() -> None:
    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_speecht5_warmstart_a1",
        "trainer=phasea_asr_warmstart",
        "experiment=phasea_asr_warmstart_a1_eval",
    )

    assert cfg.data.dataset_name == "librispeech_phasea_clean100_devclean"
    assert cfg.model.name == "asr_speecht5_warmstart_a1"
    assert cfg.model.pretrained_model_name_or_path == "microsoft/speecht5_asr"
    assert cfg.model.processor_name_or_path == "microsoft/speecht5_asr"
    assert cfg.model.local_files_only is True
    assert cfg.model.cache_dir in (None, "null")
    assert cfg.model.freeze_backbone is True
    assert list(cfg.model.trainable_modules) == ["model.speecht5.decoder"]
    assert list(cfg.model.future_unfreeze_modules) == ["model.speecht5.encoder"]
    assert cfg.trainer.learning_rate == pytest.approx(1.0e-4)
    assert cfg.experiment.name == "phasea_asr_warmstart_a1_eval"
    assert get_model_spec("asr_speecht5_warmstart_a1").family == "asr_only"
    assert get_model_spec("asr_speecht5_warmstart_a1").supports_checkpointless_evaluate is False


def test_tts_baseline_leaves_compose_with_tts_task() -> None:
    cfg = compose_config("task=tts_only", "data=libritts", "model=tts_mel")

    assert cfg.data.dataset_name == "libritts"
    assert cfg.model.name == "tts_mel"


def test_tts_repair_leaves_compose_with_tts_task() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair",
        "model=tts_speecht5_repair",
        "experiment=phasea_tts_repair_eval",
    )

    assert cfg.data.dataset_name == "libritts_repair"
    assert cfg.data.sample_rate_hz == 22050
    assert cfg.data.mel_backend == "hifigan_v3_ljspeech"
    assert cfg.data.max_mel_frames == cfg.model.max_speech_positions
    assert cfg.data.overlength_policy == "filter"
    assert cfg.model.name == "tts_speecht5_repair"
    assert cfg.model.max_speech_positions >= 2304
    assert cfg.experiment.tts_waveform_backend == "hifigan_v3_ljspeech"


def test_tts_repair_model_builds_and_targets_u1_parameter_band() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair",
        "model=tts_speecht5_repair",
        "experiment=phasea_tts_repair_u1",
    )

    model = TTSTask(cfg).build_model()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert model.__class__.__name__ == "TTSSpeechT5RepairModel"
    assert 100_000_000 <= parameter_count <= 180_000_000
    assert get_model_spec("tts_speecht5_repair").family == "tts_only"


def test_tts_repair_u2_leaves_compose_with_tts_task() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair",
        "model=tts_speecht5_repair_u2",
        "experiment=phasea_tts_repair_u2_eval",
    )

    assert cfg.data.dataset_name == "libritts_repair"
    assert cfg.model.name == "tts_speecht5_repair_u2"
    assert cfg.model.reduction_factor == 2
    assert cfg.model.stop_threshold == pytest.approx(0.5)
    assert cfg.model.stop_loss_weight > 0.0
    assert cfg.model.max_speech_positions == cfg.data.max_mel_frames
    assert cfg.experiment.tts_waveform_backend == "hifigan_v3_ljspeech"


def test_tts_repair_u2_model_builds_and_targets_parameter_band() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair",
        "model=tts_speecht5_repair_u2",
        "experiment=phasea_tts_repair_u2",
    )

    model = TTSTask(cfg).build_model()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert model.__class__.__name__ == "TTSSpeechT5RepairU2Model"
    assert 100_000_000 <= parameter_count <= 180_000_000
    assert get_model_spec("tts_speecht5_repair_u2").family == "tts_only"


def test_tts_speecht5_external_control_eval_leaf_composes() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout_repair_u3",
        "model=tts_speecht5_external_control",
        "experiment=phasea_tts_speecht5_control_eval",
    )

    assert cfg.data.dataset_name == "libritts_phasea_clean100_holdout_repair_u3"
    assert cfg.data.sample_rate_hz == 16000
    assert cfg.data.mel_backend == "speecht5_tts"
    assert cfg.data.reference_mode == "same_speaker_audio"
    assert list(cfg.data.reference_splits) == ["train-clean-100"]
    assert cfg.data.speaker_embedding_cache_dir in (None, "null")
    assert cfg.model.name == "tts_speecht5_external_control"
    assert cfg.model.speaker_embedding_backend == "wavlm_base_plus_sv"
    assert cfg.experiment.tts_waveform_backend == "speecht5_hifigan"
    assert cfg.experiment.checkpoint_path in (None, "null")
    assert get_model_spec("tts_speecht5_external_control").supports_checkpointless_evaluate is True


def test_tts_speecht5_faithful_u3_leaves_compose_with_tts_task() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u3",
        "model=tts_speecht5_faithful_u3",
        "trainer=phasea_tts_repair",
        "experiment=phasea_tts_repair_u3_eval",
    )

    assert cfg.data.dataset_name == "libritts_repair_u3"
    assert cfg.data.sample_rate_hz == 16000
    assert cfg.data.mel_backend == "speecht5_tts"
    assert cfg.data.reference_mode == "same_speaker_audio"
    assert cfg.data.speaker_embedding_cache_dir in (None, "null")
    assert cfg.model.name == "tts_speecht5_faithful_u3"
    assert cfg.model.reduction_factor == 2
    assert cfg.model.use_guided_attention_loss is True
    assert cfg.model.speaker_embedding_backend == "wavlm_base_plus_sv"
    assert cfg.model.max_speech_positions == cfg.data.max_mel_frames
    assert cfg.experiment.tts_waveform_backend == "speecht5_hifigan"


def test_tts_speecht5_faithful_u3_model_builds_with_guided_attention_and_parameter_band() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u3",
        "model=tts_speecht5_faithful_u3",
        "trainer=phasea_tts_repair",
        "experiment=phasea_tts_repair_u3",
    )

    model = TTSTask(cfg).build_model()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert model.__class__.__name__ == "TTSSpeechT5FaithfulU3Model"
    assert 100_000_000 <= parameter_count <= 180_000_000
    assert getattr(model, "uses_continuous_speaker_conditioning", False) is True
    assert getattr(model, "uses_guided_attention_loss", False) is True
    assert getattr(model, "uses_native_train_loss", False) is True
    assert get_model_spec("tts_speecht5_faithful_u3").family == "tts_only"


def test_tts_speecht5_faithful_u3_full_alignment_data_leaf_composes_with_canonical_cache() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout_repair_u3_full_alignment",
        "model=tts_speecht5_faithful_u3",
        "trainer=phasea_tts_repair",
        "experiment=phasea_tts_repair_u3_eval",
    )

    assert cfg.data.dataset_name == "libritts_phasea_clean100_holdout_repair_u3_full_alignment"
    assert cfg.data.reference_mode == "same_speaker_audio"
    assert list(cfg.data.reference_splits) == ["train-clean-100"]
    assert cfg.data.speaker_embedding_cache_dir == (
        "/data0/determined/users/andywu/workplace/artifacts/speaker_embeddings/wavlm_base_plus_sv/LibriTTS_R"
    )


def test_tts_speecht5_faithful_u3_full_alignment_repair_leaf_composes_with_canonical_cache() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u3_full_alignment",
        "model=tts_speecht5_faithful_u3",
        "trainer=phasea_tts_repair",
        "experiment=phasea_tts_repair_u3_eval",
    )

    assert cfg.data.dataset_name == "libritts_repair_u3_full_alignment"
    assert cfg.data.reference_mode == "same_speaker_audio"
    assert list(cfg.data.reference_splits) == ["train-clean-100"]
    assert cfg.data.speaker_embedding_cache_dir == (
        "/data0/determined/users/andywu/workplace/artifacts/speaker_embeddings/wavlm_base_plus_sv/LibriTTS_R"
    )


def test_unified_u3_full_alignment_data_leaf_composes_with_canonical_cache() -> None:
    cfg = compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_phasea_clean100_holdout_a1_aligned_u3_full_alignment",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful",
        "experiment=phasea_unified_speecht5_u3_full_share",
    )

    assert cfg.data.dataset_name == "unified_phasea_clean100_holdout_a1_aligned_u3_full_alignment"
    assert cfg.data.tts.reference_mode == "same_speaker_audio"
    assert list(cfg.data.tts.reference_splits) == ["train-clean-100"]
    assert cfg.data.tts.speaker_embedding_cache_dir == (
        "/data0/determined/users/andywu/workplace/artifacts/speaker_embeddings/wavlm_base_plus_sv/LibriTTS_R"
    )


def test_unified_u3_full_alignment_experiment_leaves_compose() -> None:
    train_cfg = compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_phasea_clean100_holdout_a1_aligned_u3_full_alignment",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful",
        "experiment=phasea_unified_speecht5_u3_full_share_full_alignment",
    )
    eval_cfg = compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_phasea_clean100_holdout_a1_aligned_u3_full_alignment",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful",
        "experiment=phasea_unified_speecht5_u3_full_share_full_alignment_eval",
    )

    assert train_cfg.experiment.name == "phasea_unified_speecht5_u3_full_share_full_alignment"
    assert list(train_cfg.experiment.readout_steps) == [500, 1000, 2000]
    assert eval_cfg.experiment.name == "phasea_unified_speecht5_u3_full_share_full_alignment_eval"
    assert eval_cfg.experiment.tts_eval_profile == "fast"
    assert eval_cfg.experiment.tts_waveform_backend == "speecht5_hifigan"


def test_unified_u3_tts_calibration_surface_composes() -> None:
    cfg = compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_phasea_clean100_holdout_a1_aligned_u3_full_alignment",
        "model=unified_speecht5_u3_full_share_tts_calibration",
        "trainer=phasea_unified_speecht5_u3_tts_calibration",
        "experiment=phasea_unified_speecht5_u3_full_share_tts_calibration",
    )

    assert cfg.task.name == "unified_speecht5_u3_full_share"
    assert cfg.model.name == "unified_speecht5_u3_full_share"
    assert cfg.model.freeze_backbone is True
    assert cfg.model.speaker_embedding_backend == "wavlm_base_plus_sv"
    assert cfg.data.tts.reference_mode == "same_speaker_audio"
    assert cfg.data.tts.speaker_embedding_cache_dir not in (None, "", "null")
    assert cfg.trainer.learning_rate == pytest.approx(5.0e-4)
    assert cfg.experiment.name == "phasea_unified_speecht5_u3_full_share_tts_calibration"
    assert cfg.experiment.training_modalities == "tts"
    assert cfg.experiment.eval_modalities == "tts"


def test_unified_u3_tts_continuation_surface_composes() -> None:
    cfg = compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_phasea_clean100_holdout_a1_aligned_u3_full_alignment",
        "model=unified_speecht5_u3_full_share_tts_continuation",
        "trainer=phasea_unified_speecht5_u3_tts_continuation",
        "experiment=phasea_unified_speecht5_u3_full_share_tts_continuation",
    )

    assert cfg.task.name == "unified_speecht5_u3_full_share"
    assert cfg.model.name == "unified_speecht5_u3_full_share"
    assert cfg.model.freeze_backbone is True
    assert cfg.model.freeze_profile == "tts_continuation"
    assert cfg.model.speaker_embedding_backend == "wavlm_base_plus_sv"
    assert cfg.trainer.learning_rate == pytest.approx(1.0e-4)
    assert cfg.experiment.name == "phasea_unified_speecht5_u3_full_share_tts_continuation"
    assert cfg.experiment.resume_from_checkpoint is True
    assert cfg.experiment.resume_optimizer_state is False
    assert cfg.experiment.training_modalities == "tts"
    assert cfg.experiment.eval_modalities == "tts"
    assert list(cfg.experiment.readout_steps) == [250, 500, 1000, 2000]


def test_tts_speecht5_warmstart_a1_leaves_compose_with_tts_task() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_a1",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_a1_eval",
    )

    assert cfg.data.dataset_name == "libritts_repair_u4a"
    assert cfg.data.sample_rate_hz == 16000
    assert cfg.data.mel_backend == "speecht5_tts"
    assert cfg.data.speecht5_processor_name_or_path == "microsoft/speecht5_tts"
    assert cfg.data.speecht5_local_files_only is True
    assert cfg.data.speecht5_cache_dir in (None, "null")
    assert cfg.data.reference_mode == "none"
    assert cfg.data.speaker_id_mode == "stable_corpus_id"
    assert cfg.data.reuse_dataset_instance_across_epochs is True
    assert cfg.data.pin_memory is True
    assert cfg.data.persistent_workers is True
    assert cfg.data.prefetch_factor == 4
    assert cfg.data.mel_cache_dir in (None, "null")
    assert cfg.data.speaker_embedding_cache_dir in (None, "null")
    assert cfg.model.name == "tts_speecht5_warmstart_a1"
    assert cfg.model.pretrained_model_name_or_path == "microsoft/speecht5_tts"
    assert cfg.model.processor_name_or_path == "microsoft/speecht5_tts"
    assert cfg.model.freeze_backbone is True
    assert list(cfg.model.trainable_modules)
    assert list(cfg.model.future_unfreeze_modules)
    assert cfg.experiment.tts_waveform_backend == "speecht5_hifigan"
    assert cfg.experiment.tts_eval_profile == "fast"
    assert cfg.experiment.eval_progress_every_n_batches == 25
    assert cfg.experiment.eval_summary_path in (None, "null")
    assert get_model_spec("tts_speecht5_warmstart_a1").supports_checkpointless_evaluate is True


def test_tts_speecht5_warmstart_u4a_alias_leaves_still_compose() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_u4a",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_u4a_eval",
    )

    assert cfg.model.name == "tts_speecht5_warmstart_u4a"
    assert cfg.experiment.name == "phasea_tts_warmstart_u4a_eval"
    assert get_model_spec("tts_speecht5_warmstart_u4a").supports_checkpointless_evaluate is True


def test_unified_speecht5_u1_factorized_leaves_compose_with_anchor_aligned_surfaces() -> None:
    cfg = compose_config(
        "task=unified_speecht5_u1_factorized",
        "data=unified_phasea_clean100_holdout_a1_aligned",
        "model=unified_speecht5_u1_factorized",
        "trainer=phasea_unified",
        "experiment=phasea_unified_speecht5_u1_factorized_eval",
    )

    assert cfg.task.name == "unified_speecht5_u1_factorized"
    assert cfg.task.family == "unified"
    assert cfg.data.dataset_name == "unified_phasea_clean100_holdout_a1_aligned"
    assert cfg.data.asr.sample_rate_hz == 16000
    assert cfg.data.tts.sample_rate_hz == 16000
    assert cfg.data.tts.mel_backend == "speecht5_tts"
    assert cfg.data.tts.speecht5_processor_name_or_path == "microsoft/speecht5_tts"
    assert cfg.data.tts.speaker_id_mode == "stable_corpus_id"
    assert cfg.model.name == "unified_speecht5_u1_factorized"
    assert cfg.model.asr_pretrained_model_name_or_path == "microsoft/speecht5_asr"
    assert cfg.model.tts_pretrained_model_name_or_path == "microsoft/speecht5_tts"
    assert cfg.model.freeze_backbone is True
    assert list(cfg.model.trainable_modules)
    assert list(cfg.model.future_unfreeze_modules)
    assert cfg.experiment.name == "phasea_unified_speecht5_u1_factorized_eval"
    assert cfg.experiment.training_modalities == "joint"
    assert cfg.experiment.eval_modalities == "all"
    assert cfg.experiment.tts_waveform_backend == "speecht5_hifigan"
    assert get_model_spec("unified_speecht5_u1_factorized").family == "unified"


def test_unified_speecht5_u3_full_share_eval_surface_keeps_continuous_reference_audio_defaults() -> None:
    cfg = compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_phasea_clean100_holdout_a1_aligned_u3",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful",
        "experiment=phasea_unified_speecht5_u3_full_share_eval",
    )

    assert cfg.task.name == "unified_speecht5_u3_full_share"
    assert cfg.task.family == "unified"
    assert cfg.data.dataset_name == "unified_phasea_clean100_holdout_a1_aligned_u3"
    assert cfg.data.tts.mel_backend == "speecht5_tts"
    assert cfg.data.tts.reference_mode == "same_speaker_audio"
    assert list(cfg.data.tts.reference_splits) == ["train-clean-100"]
    assert cfg.model.name == "unified_speecht5_u3_full_share"
    assert cfg.model.speaker_embedding_backend == "wavlm_base_plus_sv"
    assert cfg.experiment.name == "phasea_unified_speecht5_u3_full_share_eval"
    assert cfg.experiment.tts_eval_profile == "full"
    assert cfg.experiment.tts_waveform_backend == "speecht5_hifigan"
    assert get_model_spec("unified_speecht5_u3_full_share").family == "unified"


def test_unified_speecht5_u3_full_share_clean100k_surface_uses_pure_clean_training_and_devclean_eval() -> None:
    cfg = compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_unified_speecht5_u3_full_share_clean100k_eval",
    )

    assert cfg.task.name == "unified_speecht5_u3_full_share"
    assert cfg.data.dataset_name == "unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment"
    assert cfg.data.asr.dataset_root == "/data0/determined/users/andywu/data/raw/LibriSpeech/train"
    assert cfg.data.asr.eval_dataset_root == "/data0/determined/users/andywu/data/raw/LibriSpeech/dev"
    assert list(cfg.data.asr.split) == ["train-clean-100", "train-clean-360"]
    assert list(cfg.data.tts.split) == ["train-clean-100", "train-clean-360"]
    assert cfg.data.tts.dataset_root == "/data0/determined/users/andywu/data/raw/LibriTTS_R/train"
    assert cfg.data.tts.eval_dataset_root == "/data0/determined/users/andywu/data/raw/LibriTTS_R/dev"
    assert cfg.data.tts.holdout_manifest == "/data0/determined/users/andywu/workplace/data/manifests/libritts_train_clean_100_phasea_holdout.tsv"
    assert cfg.data.asr.eval_split == "dev-clean"
    assert cfg.data.tts.eval_split == "dev-clean"
    assert cfg.data.tts.secondary_eval_split == "eval-heldout"
    assert cfg.data.tts.reference_mode == "same_speaker_audio"
    assert cfg.data.tts.mel_cache_dir == "/data0/determined/users/andywu/workplace/artifacts/mel_cache/speecht5_tts/LibriTTS_R"
    assert cfg.data.asr.eval_batch_size == 16
    assert cfg.data.tts.eval_batch_size == 8
    assert cfg.model.speaker_embedding_backend == "wavlm_base_plus_sv"
    assert cfg.trainer.max_steps == 100000
    assert cfg.trainer.log_every_n_steps == 10
    assert cfg.experiment.name == "phasea_unified_speecht5_u3_full_share_clean100k_eval"
    assert cfg.experiment.eval_batches == 0
    assert cfg.experiment.eval_modalities == "all"


def test_unified_speecht5_u3_full_share_clean100k_sweep_eval_surface_is_fast_and_artifact_light() -> None:
    cfg = compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_unified_speecht5_u3_full_share_clean100k_sweep_eval",
    )

    assert cfg.task.name == "unified_speecht5_u3_full_share"
    assert cfg.data.dataset_name == "unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment"
    assert cfg.experiment.name == "phasea_unified_speecht5_u3_full_share_clean100k_sweep_eval"
    assert cfg.experiment.eval_batches == 0
    assert cfg.experiment.eval_modalities == "all"
    assert cfg.experiment.tts_eval_profile == "fast"
    assert cfg.experiment.tts_save_artifacts is False
    assert cfg.experiment.tts_artifact_examples == 0
    assert cfg.experiment.tts_metric_examples == 0
    assert cfg.experiment.asr_decode_examples == 0
    assert cfg.experiment.compute_asr_beam_metrics is True
    assert cfg.experiment.eval_progress_every_n_batches == 25
    assert cfg.experiment.eval_summary_path in (None, "null")


def test_unified_speecht5_u_full_leaves_compose_with_explicit_official_base_fallback_contract() -> None:
    cfg = compose_config(
        "task=unified_speecht5_u_full",
        "data=unified_phasea_clean100_holdout_a1_aligned",
        "model=unified_speecht5_u_full",
        "trainer=phasea_unified",
        "experiment=phasea_unified_speecht5_u_full_eval",
    )

    assert cfg.task.name == "unified_speecht5_u_full"
    assert cfg.task.family == "unified"
    assert cfg.data.dataset_name == "unified_phasea_clean100_holdout_a1_aligned"
    assert cfg.model.name == "unified_speecht5_u_full"
    assert cfg.model.asr_pretrained_model_name_or_path == "microsoft/speecht5_asr"
    assert cfg.model.tts_pretrained_model_name_or_path == "microsoft/speecht5_tts"
    assert cfg.model.official_base_repo_id == "ajyy/SpeechT5"
    assert cfg.model.official_base_checkpoint_file == "speecht5_base.pt"
    assert cfg.model.shared_backbone_init_strategy == "task_checkpoint_fallback"
    assert cfg.model.shared_backbone_init_source == "asr"
    assert cfg.model.freeze_backbone is True
    assert list(cfg.model.trainable_modules) == [
        "shared_wrapped_encoder",
        "shared_wrapped_decoder",
        "asr_model.speecht5.decoder.prenet",
        "tts_speaker_embedding",
        "tts_speaker_embedding_projection",
        "tts_model.speech_decoder_postnet",
    ]
    assert list(cfg.model.future_unfreeze_modules) == [
        "asr_model.speecht5.encoder.prenet",
        "tts_model.speecht5.encoder.prenet",
        "tts_model.speecht5.decoder",
        "tts_model.speech_decoder_prenet",
    ]
    assert cfg.experiment.name == "phasea_unified_speecht5_u_full_eval"
    assert cfg.experiment.training_modalities == "joint"
    assert cfg.experiment.eval_modalities == "all"
    assert get_model_spec("unified_speecht5_u_full").family == "unified"

def test_phasea_tts_warmstart_trainer_encodes_freeze_first_defaults_for_a1_tts() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair_u4a",
        "model=tts_speecht5_warmstart_a1",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_a1",
    )

    assert cfg.trainer.max_steps == 100000
    assert cfg.trainer.lr_scheduler == "linear_warmup_cosine_decay"
    assert cfg.trainer.warmup_steps == 1000
    assert cfg.trainer.learning_rate == pytest.approx(1.0e-4)
    assert cfg.trainer.min_learning_rate == pytest.approx(1.0e-5)

def test_phasea_tts_repair_trainer_encodes_warmup_decay_defaults_for_u2() -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_repair",
        "model=tts_speecht5_repair_u2",
        "trainer=phasea_tts_repair",
        "experiment=phasea_tts_repair_u2",
    )

    assert cfg.trainer.max_steps == 100000
    assert cfg.trainer.lr_scheduler == "linear_warmup_cosine_decay"
    assert cfg.trainer.warmup_steps == 2000
    assert cfg.trainer.min_learning_rate == pytest.approx(5.0e-5)
    assert cfg.trainer.data_seed == 1337


def test_phasea_data_and_experiment_leaves_compose() -> None:
    tts_cfg = compose_config("task=tts_only", "data=libritts_phasea_clean100_holdout", "model=tts_mel", "experiment=phasea_eval")
    assert tts_cfg.data.eval_split == "eval-heldout"
    assert tts_cfg.data.holdout_protocol == "speaker_preserving_utterance_holdout"
    assert tts_cfg.experiment.asr_decode_examples == 16
    assert tts_cfg.experiment.tts_eval_profile == "full"

    asr_cfg = compose_config("task=asr_only", "data=librispeech_phasea_clean100_devclean", "model=asr_ctc", "experiment=phasea_eval")
    assert asr_cfg.data.eval_split == "dev-clean"

    unified_cfg = compose_config(
        "task=unified_shared_trunk",
        "data=unified_phasea_clean100_holdout",
        "model=unified_shared_trunk",
        "experiment=phasea_eval",
    )
    assert unified_cfg.data.asr.eval_split == "dev-clean"
    assert unified_cfg.data.tts.eval_split == "eval-heldout"


def test_phasea_fast_tts_eval_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_shared_trunk",
        "data=unified_phasea_clean100_holdout",
        "model=unified_shared_trunk",
        "experiment=phasea_eval_fast_tts",
    )

    assert cfg.experiment.eval_modalities == "tts"
    assert cfg.experiment.compute_asr_beam_metrics is False
    assert cfg.experiment.tts_eval_profile == "fast"
    assert cfg.experiment.tts_metric_examples == 64
    assert cfg.experiment.tts_artifact_examples == 0
    assert cfg.experiment.tts_save_artifacts is False


def test_phasea_recipe_leaves_encode_new_budgets_and_readouts() -> None:
    asr_cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_ctc",
        "trainer=phasea_asr",
        "experiment=phasea_asr_baseline",
    )
    assert asr_cfg.trainer.max_steps == 80000
    assert asr_cfg.trainer.log_every_n_steps == 100
    assert asr_cfg.experiment.name == "phasea_asr_baseline"
    assert list(asr_cfg.experiment.readout_steps) == [20000, 40000, 60000, 80000]

    tts_cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout",
        "model=tts_mel",
        "trainer=phasea_tts",
        "experiment=phasea_tts_baseline",
    )
    assert tts_cfg.trainer.max_steps == 100000
    assert tts_cfg.trainer.log_every_n_steps == 100
    assert tts_cfg.experiment.name == "phasea_tts_baseline"
    assert list(tts_cfg.experiment.readout_steps) == [20000, 40000, 60000, 80000, 100000]

    unified_cfg = compose_config(
        "task=unified_shared_trunk",
        "data=unified_phasea_clean100_holdout",
        "model=unified_shared_trunk",
        "trainer=phasea_unified",
        "experiment=phasea_unified_shared_trunk",
    )
    assert unified_cfg.trainer.max_steps == 120000
    assert unified_cfg.trainer.log_every_n_steps == 100
    assert unified_cfg.experiment.name == "phasea_unified_shared_trunk"
    assert list(unified_cfg.experiment.readout_steps) == [40000, 80000, 120000]
    assert unified_cfg.experiment.multitask_sampling == "alternating"

    unified_u3_cfg = compose_config(
        "task=unified_speecht5_u3_full_share",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=unified_speecht5_u3_full_share",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_unified_speecht5_u3_full_share_clean100k",
    )
    assert unified_u3_cfg.trainer.max_steps == 100000
    assert unified_u3_cfg.trainer.log_every_n_steps == 10
    assert unified_u3_cfg.experiment.name == "phasea_unified_speecht5_u3_full_share_clean100k"
    assert (
        unified_u3_cfg.data.tts.mel_cache_dir
        == "/data0/determined/users/andywu/workplace/artifacts/mel_cache/speecht5_tts/LibriTTS_R"
    )
    assert list(unified_u3_cfg.experiment.readout_steps) == [
        10000,
        20000,
        30000,
        40000,
        50000,
        60000,
        70000,
        80000,
        90000,
        100000,
    ]


def test_phasea_tts_and_unified_models_reserve_stable_libritts_speaker_id_space() -> None:
    tts_cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout",
        "model=tts_mel",
        "trainer=phasea_tts",
        "experiment=phasea_tts_baseline",
    )
    unified_cfg = compose_config(
        "task=unified_shared_trunk",
        "data=unified_phasea_clean100_holdout",
        "model=unified_shared_trunk",
        "trainer=phasea_unified",
        "experiment=phasea_unified_shared_trunk",
    )

    assert tts_cfg.model.num_speakers >= 9000
    assert unified_cfg.model.num_speakers >= 9000


def test_active_phasea_model_defaults_are_credible_scale() -> None:
    tokenizer = GraphemeTokenizer()

    asr_cfg = OmegaConf.to_container(compose_config("model=asr_ctc").model, resolve=True)
    asr_cfg.pop("name")
    asr_model = ASRCTCModel(vocab_size=tokenizer.vocab_size, **asr_cfg)
    asr_params = sum(parameter.numel() for parameter in asr_model.parameters())
    assert 10_000_000 <= asr_params <= 25_000_000

    tts_cfg = OmegaConf.to_container(compose_config("model=tts_mel").model, resolve=True)
    tts_cfg.pop("name")
    tts_cfg.pop("length_loss_weight")
    tts_model = TTSMelModel(vocab_size=tokenizer.vocab_size, **tts_cfg)
    tts_params = sum(parameter.numel() for parameter in tts_model.parameters())
    assert 10_000_000 <= tts_params <= 25_000_000

    unified_cfg = OmegaConf.to_container(compose_config("model=unified_shared_trunk").model, resolve=True)
    unified_cfg.pop("name")
    unified_cfg.pop("length_loss_weight")
    unified_model = SharedTrunkModel(vocab_size=tokenizer.vocab_size, **unified_cfg)
    unified_params = sum(parameter.numel() for parameter in unified_model.parameters())
    assert 10_000_000 <= unified_params <= 25_000_000


def test_each_unified_variant_composes_with_unified_leaves() -> None:
    for task_name, model_name in (
        ("unified_full_share", "unified_full_share"),
        ("unified_shared_trunk", "unified_shared_trunk"),
        ("unified_factorized", "unified_factorized"),
    ):
        cfg = compose_config(
            f"task={task_name}",
            "data=unified_librispeech_libritts",
            f"model={model_name}",
            "experiment=unified_alternating",
        )

        assert cfg.data.dataset_name == "unified_librispeech_libritts"
        assert cfg.model.name == model_name
        assert cfg.experiment.multitask_sampling == "alternating"


def test_unified_staged_experiment_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_libritts",
        "model=unified_factorized",
        "experiment=unified_staged",
    )

    assert cfg.experiment.name == "unified_staged"
    assert cfg.experiment.resume_from_checkpoint is True
    assert cfg.experiment.staged_shared_grad_scale == 0.1
    assert cfg.experiment.zc_speaker_adv_loss_weight == 1.0
    assert cfg.experiment.za_speaker_cls_loss_weight == 1.0
    assert cfg.experiment.zc_speaker_adv_loss_weight_end == 0.5
    assert cfg.experiment.za_speaker_cls_loss_weight_end == 1.5


def test_unified_asr_extension_experiment_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_libritts",
        "model=unified_factorized",
        "experiment=unified_asr_extension",
    )

    assert cfg.experiment.name == "unified_asr_extension"
    assert cfg.experiment.multitask_sampling == "ratio"
    assert cfg.experiment.asr_steps_per_cycle == 3
    assert cfg.experiment.tts_steps_per_cycle == 1
    assert cfg.experiment.resume_from_checkpoint is True


def test_unified_large_data_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_large_libritts_large",
        "model=unified_factorized",
        "experiment=unified_staged",
    )

    assert cfg.data.dataset_name == "unified_librispeech_large_libritts_large"
    assert list(cfg.data.asr.split) == ["train-clean-100", "train-clean-360", "train-other-500"]
    assert list(cfg.data.tts.split) == ["train-clean-100", "train-clean-360", "train-other-500"]
    assert cfg.data.asr.max_speakers == 512
    assert cfg.data.tts.max_speakers == 512


def test_unified_fulltrain_data_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_fulltrain_libritts_fulltrain",
        "model=unified_factorized",
        "experiment=unified_stronger_joint",
    )

    assert cfg.data.dataset_name == "unified_librispeech_fulltrain_libritts_fulltrain"
    assert list(cfg.data.asr.split) == ["train-clean-100", "train-clean-360", "train-other-500"]
    assert list(cfg.data.tts.split) == ["train-clean-100", "train-clean-360", "train-other-500"]
    assert cfg.data.asr.max_speakers is None
    assert cfg.data.tts.max_speakers is None
    assert cfg.data.asr.batch_size == 2
    assert cfg.data.tts.batch_size == 2


def test_unified_devclean_data_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_devclean_libritts_devclean",
        "model=unified_factorized",
        "experiment=unified_stronger_joint",
    )

    assert cfg.data.dataset_name == "unified_librispeech_devclean_libritts_devclean"
    assert cfg.data.asr.split == "dev-clean"
    assert cfg.data.tts.split == "dev-clean"
    assert cfg.data.asr.max_speakers is None
    assert cfg.data.tts.max_speakers is None
    assert cfg.data.asr.batch_size == 2
    assert cfg.data.tts.batch_size == 2


def test_unified_stronger_joint_experiment_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_fulltrain_libritts_fulltrain",
        "model=unified_factorized",
        "experiment=unified_stronger_joint",
    )

    assert cfg.experiment.name == "unified_stronger_joint"
    assert cfg.experiment.multitask_sampling == "alternating"
    assert cfg.experiment.resume_from_checkpoint is False
    assert cfg.experiment.eval_batches == 0
    assert cfg.experiment.probe_batches == 0
    assert cfg.experiment.asr_beam_size == 4


def test_unified_stronger_staged_experiment_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_fulltrain_libritts_fulltrain",
        "model=unified_factorized",
        "experiment=unified_stronger_staged",
    )

    assert cfg.experiment.name == "unified_stronger_staged"
    assert cfg.experiment.multitask_sampling == "alternating"
    assert cfg.experiment.resume_from_checkpoint is True
    assert cfg.experiment.eval_batches == 0
    assert cfg.experiment.probe_batches == 0
    assert cfg.experiment.asr_beam_size == 4
    assert cfg.experiment.staged_shared_grad_scale == 0.1
    assert cfg.experiment.zc_speaker_adv_loss_weight == 1.0
    assert cfg.experiment.za_speaker_cls_loss_weight == 1.0
    assert cfg.experiment.zc_speaker_adv_loss_weight_end == 0.5
    assert cfg.experiment.za_speaker_cls_loss_weight_end == 1.5


def test_unified_stronger_asr_favor_joint_experiment_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_fulltrain_libritts_fulltrain",
        "model=unified_factorized",
        "experiment=unified_stronger_asr_favor_joint",
    )

    assert cfg.experiment.name == "unified_stronger_asr_favor_joint"
    assert cfg.experiment.multitask_sampling == "ratio"
    assert cfg.experiment.asr_steps_per_cycle == 2
    assert cfg.experiment.tts_steps_per_cycle == 1
    assert cfg.experiment.asr_ctc_loss_weight == 1.0
    assert cfg.experiment.resume_from_checkpoint is False
    assert cfg.experiment.eval_batches == 0
    assert cfg.experiment.probe_batches == 0


def test_unified_stronger_asr_favor_staged_experiment_leaf_composes() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_fulltrain_libritts_fulltrain",
        "model=unified_factorized",
        "experiment=unified_stronger_asr_favor_staged",
    )

    assert cfg.experiment.name == "unified_stronger_asr_favor_staged"
    assert cfg.experiment.multitask_sampling == "ratio"
    assert cfg.experiment.asr_steps_per_cycle == 2
    assert cfg.experiment.tts_steps_per_cycle == 1
    assert cfg.experiment.asr_ctc_loss_weight == 1.0
    assert cfg.experiment.resume_from_checkpoint is True
    assert cfg.experiment.eval_batches == 0
    assert cfg.experiment.probe_batches == 0
    assert cfg.experiment.zc_speaker_adv_loss_weight_end == 0.5
    assert cfg.experiment.za_speaker_cls_loss_weight_end == 1.5


def test_unified_stronger_full_coverage_compose_with_model_override() -> None:
    cfg = compose_config(
        "task=unified_factorized",
        "data=unified_librispeech_fulltrain_libritts_fulltrain",
        "model=unified_factorized",
        "experiment=unified_stronger_joint",
        "model.num_speakers=2338",
    )

    assert cfg.model.num_speakers == 2338
    assert cfg.data.asr.max_speakers is None
    assert cfg.data.tts.max_speakers is None


def test_runtime_defaults_target_gpu_two_and_three() -> None:
    cfg = compose_config()

    assert cfg.runtime.cuda_visible_devices == "2,3"
    assert cfg.runtime.nproc_per_node == 2


def test_single_gpu_runtime_fallback_is_available() -> None:
    cfg = compose_config("runtime=single_gpu")

    assert cfg.runtime.cuda_visible_devices == "0"
    assert cfg.runtime.nproc_per_node == 1


@pytest.mark.parametrize("model_name", CANONICAL_MODEL_LEAVES)
def test_canonical_model_leaves_compose(model_name: str) -> None:
    cfg = compose_config(f"model={model_name}")

    assert cfg.model.name == model_name


@pytest.mark.parametrize(("task_name", "model_name"), CANONICAL_TASK_MODEL_PAIRS)
def test_canonical_task_and_model_leaves_compose(task_name: str, model_name: str) -> None:
    cfg = compose_config(
        f"task={task_name}",
        "data=unified_librispeech_libritts",
        f"model={model_name}",
        "experiment=unified_canonical_ablation",
    )

    assert cfg.task.name == task_name
    assert cfg.model.name == model_name
    assert cfg.data.dataset_name == "unified_librispeech_libritts"
    assert cfg.experiment.name == "unified_canonical_ablation"


@pytest.mark.parametrize(
    ("task_name", "data_name", "model_name", "experiment_name", "runner_type"),
    RUNTIME_CONTRACTS,
)
def test_runtime_registry_and_preflight_path_for_supported_surfaces(
    task_name: str,
    data_name: str,
    model_name: str,
    experiment_name: str | None,
    runner_type: type[object],
) -> None:
    overrides = [
        f"task={task_name}",
        f"data={data_name}",
        f"model={model_name}",
        "runtime=single_gpu",
        "logging.mode=disabled",
        "trainer.max_steps=0",
        "experiment.dry_run=true",
    ]
    if experiment_name is not None:
        overrides.append(f"experiment={experiment_name}")
    cfg = compose_config(*overrides)

    task_spec = get_task_spec(str(cfg.task.name))
    model_spec = get_model_spec(str(cfg.model.name))
    runner = build_task_runner(cfg)

    assert task_spec.name == task_name
    assert model_spec.name == model_name
    assert isinstance(runner, runner_type)

    train_summary = run_train_entrypoint(cfg)
    evaluate_summary = run_evaluate_entrypoint(cfg)
    probe_summary = run_probe_entrypoint(cfg)

    for summary in (train_summary, evaluate_summary, probe_summary):
        assert f"task: {task_name}" in summary
        assert "status: dry_run" in summary
