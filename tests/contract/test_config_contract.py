from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.data.tokenizer import GraphemeTokenizer
from src.models.baselines.asr_ctc import ASRCTCModel
from src.models.baselines.tts_mel import TTSMelModel
from src.models.unified.shared_trunk import SharedTrunkModel


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
TASKS = [
    "asr_only",
    "tts_only",
    "unified_full_share",
    "unified_shared_trunk",
    "unified_factorized",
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


def test_tts_baseline_leaves_compose_with_tts_task() -> None:
    cfg = compose_config("task=tts_only", "data=libritts", "model=tts_mel")

    assert cfg.data.dataset_name == "libritts"
    assert cfg.model.name == "tts_mel"


def test_phasea_data_and_experiment_leaves_compose() -> None:
    tts_cfg = compose_config("task=tts_only", "data=libritts_phasea_clean100_holdout", "model=tts_mel", "experiment=phasea_eval")
    assert tts_cfg.data.eval_split == "eval-heldout"
    assert tts_cfg.data.holdout_protocol == "speaker_preserving_utterance_holdout"
    assert tts_cfg.experiment.asr_decode_examples == 16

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
