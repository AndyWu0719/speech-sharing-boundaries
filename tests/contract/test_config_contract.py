from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from src.evaluate import run as run_evaluate_entrypoint
from src.models.registry import MODEL_SPECS, get_model_spec
from src.tasks.asr_task import ASRTask
from src.tasks.registry import TASK_SPECS, get_task_spec
from src.tasks.runner import build_task_runner
from src.tasks.tts_task import TTSTask
from src.tasks.unified_task import UnifiedTask
from src.train import run as run_train_entrypoint


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

ACTIVE_TASKS = [
    "asr_only",
    "tts_only",
    "full_shared_baseline",
    "shared_trunk_baseline",
    "private_tts_tail_control",
    "factorized_baseline",
]

ACTIVE_MODELS = [
    "asr_speecht5_warmstart_a1",
    "full_shared_asr_family_baseline",
    "factorized_asr_family_baseline",
    "tts_speecht5_external_control",
    "tts_speecht5_warmstart_a1",
    "full_shared_tts_family_baseline",
    "factorized_tts_family_baseline",
    "full_shared_baseline",
    "shared_trunk_baseline",
    "private_tts_tail_control",
    "factorized_baseline",
]


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def test_root_hydra_groups_are_present() -> None:
    cfg = compose_config()

    for key in ("task", "data", "model", "trainer", "logging", "runtime", "experiment"):
        assert key in cfg


def test_active_task_leaves_compose() -> None:
    for task_name in ACTIVE_TASKS:
        cfg = compose_config(f"task={task_name}")
        assert cfg.task.name == task_name
        assert get_task_spec(task_name) == TASK_SPECS[task_name]


def test_model_registry_contains_only_current_surface() -> None:
    assert set(MODEL_SPECS) == set(ACTIVE_MODELS)
    for model_name in ACTIVE_MODELS:
        assert get_model_spec(model_name) == MODEL_SPECS[model_name]


def test_current_runner_contracts_resolve_expected_task_classes() -> None:
    contracts = [
        (
            "task=asr_only",
            "data=librispeech_phasea_clean100_devclean",
            "model=asr_speecht5_warmstart_a1",
            "trainer=phasea_asr_warmstart",
            "experiment=phasea_asr_warmstart_a1",
            ASRTask,
        ),
        (
            "task=asr_only",
            "data=librispeech_phasea_trainclean460_devclean",
            "model=full_shared_asr_family_baseline",
            "trainer=phasea_asr_family_baseline_100k",
            "experiment=phasea_full_shared_asr_family_baseline_clean100k",
            ASRTask,
        ),
        (
            "task=asr_only",
            "data=librispeech_phasea_trainclean460_devclean",
            "model=factorized_asr_family_baseline",
            "trainer=phasea_asr_family_baseline_100k",
            "experiment=phasea_factorized_asr_family_baseline_clean100k",
            ASRTask,
        ),
        (
            "task=tts_only",
            "data=libritts_phasea_clean100_holdout",
            "model=tts_speecht5_warmstart_a1",
            "trainer=phasea_tts_warmstart",
            "experiment=phasea_tts_warmstart_a1",
            TTSTask,
        ),
        (
            "task=tts_only",
            "data=libritts_phasea_trainclean460_devclean",
            "model=full_shared_tts_family_baseline",
            "trainer=phasea_tts_family_baseline_100k",
            "experiment=phasea_full_shared_tts_family_baseline_clean100k",
            TTSTask,
        ),
        (
            "task=tts_only",
            "data=libritts_phasea_trainclean460_devclean",
            "model=factorized_tts_family_baseline",
            "trainer=phasea_tts_family_baseline_100k",
            "experiment=phasea_factorized_tts_family_baseline_clean100k",
            TTSTask,
        ),
        (
            "task=full_shared_baseline",
            "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
            "model=full_shared_baseline",
            "trainer=phasea_unified_speecht5_faithful_100k",
            "experiment=phasea_full_shared_baseline_clean100k",
            UnifiedTask,
        ),
        (
            "task=shared_trunk_baseline",
            "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
            "model=shared_trunk_baseline",
            "trainer=phasea_unified_speecht5_faithful_100k",
            "experiment=phasea_shared_trunk_baseline_clean100k",
            UnifiedTask,
        ),
        (
            "task=private_tts_tail_control",
            "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
            "model=private_tts_tail_control",
            "trainer=phasea_unified_speecht5_faithful_100k",
            "experiment=phasea_private_tts_tail_control_clean100k",
            UnifiedTask,
        ),
        (
            "task=factorized_baseline",
            "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
            "model=factorized_baseline",
            "trainer=phasea_unified_speecht5_faithful_100k",
            "experiment=phasea_factorized_baseline_clean100k",
            UnifiedTask,
        ),
    ]

    for *overrides, runner_type in contracts:
        cfg = compose_config(*overrides, "runtime=single_gpu", "logging.mode=disabled")
        runner = build_task_runner(cfg)
        assert isinstance(runner, runner_type)


def test_asr_warmstart_a1_surface_is_freeze_first_and_checkpoint_backed() -> None:
    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_speecht5_warmstart_a1",
        "trainer=phasea_asr_warmstart",
        "experiment=phasea_asr_warmstart_a1_eval",
    )

    assert cfg.data.dataset_name == "librispeech_phasea_clean100_devclean"
    assert cfg.data.split == "train-clean-100"
    assert cfg.data.eval_split == "dev-clean"
    assert cfg.model.name == "asr_speecht5_warmstart_a1"
    assert cfg.model.pretrained_model_name_or_path == "microsoft/speecht5_asr"
    assert cfg.model.processor_name_or_path == "microsoft/speecht5_asr"
    assert cfg.model.freeze_backbone is True
    assert list(cfg.model.trainable_modules) == ["model.speecht5.decoder"]
    assert list(cfg.model.future_unfreeze_modules) == ["model.speecht5.encoder"]
    assert cfg.trainer.learning_rate == pytest.approx(1.0e-4)
    assert get_model_spec("asr_speecht5_warmstart_a1").family == "asr_only"
    assert get_model_spec("asr_speecht5_warmstart_a1").supports_checkpointless_evaluate is False


def test_tts_surfaces_compose_with_current_conditioning_families() -> None:
    control_cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout",
        "model=tts_speecht5_external_control",
        "experiment=phasea_tts_speecht5_control_eval",
    )
    assert control_cfg.model.name == "tts_speecht5_external_control"
    assert control_cfg.model.speaker_embedding_backend == "wavlm_base_plus_sv"
    assert control_cfg.experiment.tts_waveform_backend == "speecht5_hifigan"
    assert control_cfg.experiment.tts_eval_profile == "full"
    assert get_model_spec("tts_speecht5_external_control").supports_checkpointless_evaluate is True

    warmstart_cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout",
        "model=tts_speecht5_warmstart_a1",
        "trainer=phasea_tts_warmstart",
        "experiment=phasea_tts_warmstart_a1",
    )
    assert warmstart_cfg.model.name == "tts_speecht5_warmstart_a1"
    assert warmstart_cfg.model.pretrained_model_name_or_path == "microsoft/speecht5_tts"
    assert warmstart_cfg.model.processor_name_or_path == "microsoft/speecht5_tts"
    assert warmstart_cfg.model.freeze_backbone is True
    assert list(warmstart_cfg.model.trainable_modules) == [
        "speaker_embedding",
        "speaker_embedding_projection",
        "model.speech_decoder_postnet",
    ]
    assert list(warmstart_cfg.model.future_unfreeze_modules) == [
        "model.encoder",
        "model.decoder",
        "model.speech_decoder_prenet",
    ]
    assert get_model_spec("tts_speecht5_warmstart_a1").supports_checkpointless_evaluate is True


def test_unified_clean100k_surface_uses_pure_clean_training_and_devclean_eval() -> None:
    cfg = compose_config(
        "task=full_shared_baseline",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=full_shared_baseline",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_full_shared_baseline_clean100k_eval",
    )

    assert cfg.task.name == "full_shared_baseline"
    assert cfg.data.dataset_name == "unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment"
    assert list(cfg.data.asr.split) == ["train-clean-100", "train-clean-360"]
    assert cfg.data.asr.eval_split == "dev-clean"
    assert list(cfg.data.tts.split) == ["train-clean-100", "train-clean-360"]
    assert cfg.data.tts.eval_split == "dev-clean"
    assert cfg.data.tts.secondary_eval_split == "eval-heldout"
    assert cfg.data.tts.reference_mode == "same_speaker_audio"
    assert cfg.data.tts.mel_backend == "speecht5_tts"
    assert cfg.data.tts.index_cache_dir.endswith("/artifacts/dataset_indexes/libritts")
    assert cfg.data.tts.mel_cache_dir.endswith("/artifacts/mel_cache/speecht5_tts/LibriTTS_R")
    assert cfg.data.tts.speaker_embedding_cache_dir.endswith(
        "/artifacts/speaker_embeddings/wavlm_base_plus_sv/LibriTTS_R"
    )
    assert cfg.model.official_base_converted_dir.endswith(
        "/artifacts/speecht5_official_base/ajyy--SpeechT5__speecht5_base__hf_shared_backbone"
    )
    assert cfg.experiment.readout_steps == []
    assert cfg.experiment.tts_eval_profile == "full"


def test_factorized_clean100k_surface_uses_pure_clean_training_and_devclean_eval() -> None:
    cfg = compose_config(
        "task=factorized_baseline",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        "model=factorized_baseline",
        "trainer=phasea_unified_speecht5_faithful_100k",
        "experiment=phasea_factorized_baseline_clean100k_eval",
    )

    assert cfg.task.name == "factorized_baseline"
    assert cfg.data.dataset_name == "unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment"
    assert list(cfg.data.asr.split) == ["train-clean-100", "train-clean-360"]
    assert cfg.data.asr.eval_split == "dev-clean"
    assert list(cfg.data.tts.split) == ["train-clean-100", "train-clean-360"]
    assert cfg.data.tts.eval_split == "dev-clean"
    assert cfg.data.tts.secondary_eval_split == "eval-heldout"
    assert cfg.data.tts.reference_mode == "same_speaker_audio"
    assert cfg.data.tts.index_cache_dir.endswith("/artifacts/dataset_indexes/libritts")
    assert cfg.data.tts.mel_cache_dir.endswith("/artifacts/mel_cache/speecht5_tts/LibriTTS_R")
    assert cfg.data.tts.speaker_embedding_cache_dir.endswith(
        "/artifacts/speaker_embeddings/wavlm_base_plus_sv/LibriTTS_R"
    )
    assert cfg.experiment.readout_steps == []
    assert cfg.experiment.tts_eval_profile == "full"


@pytest.mark.parametrize(
    ("task_name", "model_name", "experiment_name"),
    [
        ("full_shared_baseline", "full_shared_baseline", "full_shared_baseline_460h_200k"),
        ("shared_trunk_baseline", "shared_trunk_baseline", "shared_trunk_baseline_460h_200k"),
        ("factorized_baseline", "factorized_baseline", "factorized_baseline_460h_200k"),
    ],
)
def test_unified_200k_cosine_surface_extends_training_budget_with_scheduler(
    task_name: str,
    model_name: str,
    experiment_name: str,
) -> None:
    cfg = compose_config(
        f"task={task_name}",
        "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
        f"model={model_name}",
        "trainer=phasea_unified_speecht5_faithful_200k_cosine",
        f"experiment={experiment_name}",
        "runtime=gpu0123",
    )

    assert cfg.trainer.max_steps == 200000
    assert cfg.trainer.lr_scheduler == "linear_warmup_cosine_decay"
    assert cfg.trainer.warmup_steps == 2000
    assert cfg.trainer.min_learning_rate == pytest.approx(1.0e-5)
    assert cfg.runtime.cuda_visible_devices == "0,1,2,3"
    assert cfg.runtime.nproc_per_node == 4
    assert cfg.experiment.readout_steps[0] == 10000
    assert cfg.experiment.readout_steps[-1] == 200000


def test_warmstart_anchor_alias_surfaces_drop_a1_from_external_names() -> None:
    asr_cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_speecht5_warmstart",
        "trainer=phasea_asr_warmstart_200k",
        "experiment=phasea_asr_warmstart_200k",
    )
    tts_cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_clean100_holdout",
        "model=tts_speecht5_warmstart",
        "trainer=phasea_tts_warmstart_200k",
        "experiment=phasea_tts_warmstart_200k",
    )

    assert asr_cfg.model.name == "asr_speecht5_warmstart"
    assert tts_cfg.model.name == "tts_speecht5_warmstart"
    assert get_model_spec("asr_speecht5_warmstart").family == "asr_only"
    assert get_model_spec("tts_speecht5_warmstart").family == "tts_only"


@pytest.mark.parametrize(
    ("experiment_name", "model_name"),
    [
        ("phasea_full_shared_tts_family_baseline_clean100k_eval", "full_shared_tts_family_baseline"),
        ("phasea_factorized_tts_family_baseline_clean100k_eval", "factorized_tts_family_baseline"),
    ],
)
def test_tts_family_gate_eval_surfaces_default_to_fast_profile(
    experiment_name: str,
    model_name: str,
) -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_trainclean460_devclean",
        f"model={model_name}",
        "trainer=phasea_tts_family_baseline_100k",
        f"experiment={experiment_name}",
    )

    assert cfg.experiment.tts_eval_profile == "fast"
    assert cfg.experiment.tts_waveform_backend == "speecht5_hifigan"


@pytest.mark.parametrize(
    ("model_name", "experiment_name"),
    [
        ("full_shared_asr_family_baseline", "phasea_full_shared_asr_family_baseline_clean100k"),
        ("factorized_asr_family_baseline", "phasea_factorized_asr_family_baseline_clean100k"),
    ],
)
def test_asr_family_baseline_train_surfaces_compose(
    model_name: str,
    experiment_name: str,
) -> None:
    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_trainclean460_devclean",
        f"model={model_name}",
        "trainer=phasea_asr_family_baseline_100k",
        f"experiment={experiment_name}",
    )

    assert cfg.task.name == "asr_only"
    assert cfg.model.name == model_name
    assert cfg.data.dataset_name == "librispeech_phasea_trainclean460_devclean"
    assert list(cfg.data.split) == ["train-clean-100", "train-clean-360"]
    assert cfg.data.eval_split == "dev-clean"
    assert cfg.data.num_workers == 0
    assert cfg.experiment.asr_decode_examples == 16


@pytest.mark.parametrize(
    ("model_name", "experiment_name"),
    [
        ("full_shared_asr_family_baseline", "phasea_full_shared_asr_family_baseline_clean100k_eval"),
        ("factorized_asr_family_baseline", "phasea_factorized_asr_family_baseline_clean100k_eval"),
    ],
)
def test_asr_family_baseline_eval_surfaces_compose(
    model_name: str,
    experiment_name: str,
) -> None:
    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_trainclean460_devclean",
        f"model={model_name}",
        "trainer=phasea_asr_family_baseline_100k",
        f"experiment={experiment_name}",
    )

    assert cfg.task.name == "asr_only"
    assert cfg.model.name == model_name
    assert cfg.data.eval_split == "dev-clean"
    assert cfg.experiment.asr_beam_size == 8


@pytest.mark.parametrize(
    ("model_name", "experiment_name"),
    [
        ("full_shared_tts_family_baseline", "phasea_full_shared_tts_family_baseline_clean100k"),
        ("factorized_tts_family_baseline", "phasea_factorized_tts_family_baseline_clean100k"),
    ],
)
def test_tts_family_baseline_train_surfaces_compose(
    model_name: str,
    experiment_name: str,
) -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_trainclean460_devclean",
        f"model={model_name}",
        "trainer=phasea_tts_family_baseline_100k",
        f"experiment={experiment_name}",
    )

    assert cfg.task.name == "tts_only"
    assert cfg.data.dataset_name == "libritts_phasea_trainclean460_devclean"
    assert list(cfg.data.split) == ["train-clean-100", "train-clean-360"]
    assert cfg.data.eval_split == "dev-clean"
    assert cfg.data.reference_mode == "same_speaker_audio"


@pytest.mark.parametrize(
    ("model_name", "experiment_name"),
    [
        ("full_shared_tts_family_baseline", "phasea_full_shared_tts_family_baseline_clean100k_eval"),
        ("factorized_tts_family_baseline", "phasea_factorized_tts_family_baseline_clean100k_eval"),
    ],
)
def test_tts_family_baseline_eval_surfaces_compose(
    model_name: str,
    experiment_name: str,
) -> None:
    cfg = compose_config(
        "task=tts_only",
        "data=libritts_phasea_trainclean460_devclean",
        f"model={model_name}",
        "trainer=phasea_tts_family_baseline_100k",
        f"experiment={experiment_name}",
    )

    assert cfg.task.name == "tts_only"
    assert cfg.data.eval_split == "dev-clean"
    assert cfg.experiment.tts_artifact_examples == 0


def test_current_train_and_unified_eval_entrypoints_support_dry_run(tmp_path: Path) -> None:
    asr_train_summary = run_train_entrypoint(
        compose_config(
            "task=asr_only",
            "data=librispeech_phasea_clean100_devclean",
            "model=asr_speecht5_warmstart_a1",
            "trainer=phasea_asr_warmstart",
            "experiment=phasea_asr_warmstart_a1",
            "runtime=single_gpu",
            "logging.mode=disabled",
            "trainer.max_steps=0",
        )
    )
    assert "status: dry_run" in asr_train_summary
    assert "task: asr_only" in asr_train_summary

    tts_train_summary = run_train_entrypoint(
        compose_config(
            "task=tts_only",
            "data=libritts_phasea_clean100_holdout",
            "model=tts_speecht5_warmstart_a1",
            "trainer=phasea_tts_warmstart",
            "experiment=phasea_tts_warmstart_a1",
            "runtime=single_gpu",
            "logging.mode=disabled",
            "trainer.max_steps=0",
        )
    )
    assert "status: dry_run" in tts_train_summary
    assert "task: tts_only" in tts_train_summary

    unified_train_summary = run_train_entrypoint(
        compose_config(
            "task=full_shared_baseline",
            "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
            "model=full_shared_baseline",
            "trainer=phasea_unified_speecht5_faithful_100k",
            "experiment=phasea_full_shared_baseline_clean100k",
            "runtime=single_gpu",
            "logging.mode=disabled",
            "trainer.max_steps=0",
        )
    )
    assert "status: dry_run" in unified_train_summary
    assert "task: full_shared_baseline" in unified_train_summary

    unified_eval_summary = run_evaluate_entrypoint(
        compose_config(
            "task=full_shared_baseline",
            "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
            "model=full_shared_baseline",
            "trainer=phasea_unified_speecht5_faithful_100k",
            "experiment=phasea_full_shared_baseline_clean100k_eval",
            "runtime=single_gpu",
            "logging.mode=disabled",
            "trainer.max_steps=0",
            "experiment.dry_run=true",
            f"experiment.checkpoint_path={tmp_path / 'dummy.pt'}",
        )
    )
    assert "status: dry_run" in unified_eval_summary
    assert "task: full_shared_baseline" in unified_eval_summary

    factorized_train_summary = run_train_entrypoint(
        compose_config(
            "task=factorized_baseline",
            "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
            "model=factorized_baseline",
            "trainer=phasea_unified_speecht5_faithful_100k",
            "experiment=phasea_factorized_baseline_clean100k",
            "runtime=single_gpu",
            "logging.mode=disabled",
            "trainer.max_steps=0",
        )
    )
    assert "status: dry_run" in factorized_train_summary
    assert "task: factorized_baseline" in factorized_train_summary

    factorized_eval_summary = run_evaluate_entrypoint(
        compose_config(
            "task=factorized_baseline",
            "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
            "model=factorized_baseline",
            "trainer=phasea_unified_speecht5_faithful_100k",
            "experiment=phasea_factorized_baseline_clean100k_eval",
            "runtime=single_gpu",
            "logging.mode=disabled",
            "trainer.max_steps=0",
            "experiment.dry_run=true",
            f"experiment.checkpoint_path={tmp_path / 'dummy_factorized_eval.pt'}",
        )
    )
    assert "status: dry_run" in factorized_eval_summary
    assert "task: factorized_baseline" in factorized_eval_summary
