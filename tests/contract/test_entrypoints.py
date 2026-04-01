import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("module_name", "overrides", "expected_strings"),
    [
        (
            "src.train",
            [
                "task=asr_only",
                "data=librispeech_phasea_clean100_devclean",
                "model=asr_speecht5_warmstart_a1",
                "trainer=phasea_asr_warmstart",
                "experiment=phasea_asr_warmstart_a1",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: asr_only"],
        ),
        (
            "src.train",
            [
                "task=tts_only",
                "data=libritts_phasea_clean100_holdout",
                "model=tts_speecht5_warmstart_a1",
                "trainer=phasea_tts_warmstart",
                "experiment=phasea_tts_warmstart_a1",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: tts_only"],
        ),
        (
            "src.train",
            [
                "task=full_shared_baseline",
                "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
                "model=full_shared_baseline",
                "trainer=phasea_unified_speecht5_faithful_100k",
                "experiment=phasea_full_shared_baseline_clean100k",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: full_shared_baseline"],
        ),
        (
            "src.train",
            [
                "task=shared_trunk_baseline",
                "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
                "model=shared_trunk_baseline",
                "trainer=phasea_unified_speecht5_faithful_200k_cosine",
                "experiment=shared_trunk_baseline_460h_200k",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: shared_trunk_baseline"],
        ),
        (
            "src.train",
            [
                "task=factorized_baseline",
                "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
                "model=factorized_baseline",
                "trainer=phasea_unified_speecht5_faithful_100k",
                "experiment=phasea_factorized_baseline_clean100k",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: factorized_baseline"],
        ),
        (
            "src.train",
            [
                "task=full_shared_baseline",
                "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
                "model=full_shared_baseline",
                "trainer=phasea_unified_speecht5_faithful_200k_cosine",
                "experiment=full_shared_baseline_460h_200k",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: full_shared_baseline"],
        ),
        (
            "src.train",
            [
                "task=factorized_baseline",
                "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
                "model=factorized_baseline",
                "trainer=phasea_unified_speecht5_faithful_200k_cosine",
                "experiment=factorized_baseline_460h_200k",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: factorized_baseline"],
        ),
        (
            "src.train",
            [
                "task=asr_only",
                "data=librispeech_phasea_trainclean460_devclean",
                "model=full_shared_asr_family_baseline",
                "trainer=phasea_asr_family_baseline_100k",
                "experiment=phasea_full_shared_asr_family_baseline_clean100k",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: asr_only"],
        ),
        (
            "src.train",
            [
                "task=tts_only",
                "data=libritts_phasea_trainclean460_devclean",
                "model=full_shared_tts_family_baseline",
                "trainer=phasea_tts_family_baseline_100k",
                "experiment=phasea_full_shared_tts_family_baseline_clean100k",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: tts_only"],
        ),
        (
            "src.train",
            [
                "task=asr_only",
                "data=librispeech_phasea_trainclean460_devclean",
                "model=factorized_asr_family_baseline",
                "trainer=phasea_asr_family_baseline_100k",
                "experiment=phasea_factorized_asr_family_baseline_clean100k",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: asr_only"],
        ),
        (
            "src.train",
            [
                "task=tts_only",
                "data=libritts_phasea_trainclean460_devclean",
                "model=factorized_tts_family_baseline",
                "trainer=phasea_tts_family_baseline_100k",
                "experiment=phasea_factorized_tts_family_baseline_clean100k",
                "trainer.max_steps=0",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["status: dry_run", "task: tts_only"],
        ),
        (
            "src.evaluate",
            [
                "task=full_shared_baseline",
                "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
                "model=full_shared_baseline",
                "trainer=phasea_unified_speecht5_faithful_100k",
                "experiment=phasea_full_shared_baseline_clean100k_eval",
                "trainer.max_steps=0",
                "experiment.dry_run=true",
                "logging.mode=disabled",
                "runtime=single_gpu",
                "experiment.checkpoint_path=/tmp/dummy_unified_eval.pt",
            ],
            ["status: dry_run", "task: full_shared_baseline"],
        ),
        (
            "src.evaluate",
            [
                "task=factorized_baseline",
                "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
                "model=factorized_baseline",
                "trainer=phasea_unified_speecht5_faithful_100k",
                "experiment=phasea_factorized_baseline_clean100k_eval",
                "trainer.max_steps=0",
                "experiment.dry_run=true",
                "logging.mode=disabled",
                "runtime=single_gpu",
                "experiment.checkpoint_path=/tmp/dummy_factorized_eval.pt",
            ],
            ["status: dry_run", "task: factorized_baseline"],
        ),
        (
            "src.evaluate",
            [
                "task=asr_only",
                "data=librispeech_phasea_trainclean460_devclean",
                "model=full_shared_asr_family_baseline",
                "trainer=phasea_asr_family_baseline_100k",
                "experiment=phasea_full_shared_asr_family_baseline_clean100k_eval",
                "trainer.max_steps=0",
                "experiment.dry_run=true",
                "logging.mode=disabled",
                "runtime=single_gpu",
                "experiment.checkpoint_path=/tmp/dummy_full_shared_asr_family_baseline.pt",
            ],
            ["status: dry_run", "task: asr_only"],
        ),
        (
            "src.evaluate",
            [
                "task=tts_only",
                "data=libritts_phasea_trainclean460_devclean",
                "model=full_shared_tts_family_baseline",
                "trainer=phasea_tts_family_baseline_100k",
                "experiment=phasea_full_shared_tts_family_baseline_clean100k_eval",
                "trainer.max_steps=0",
                "experiment.dry_run=true",
                "logging.mode=disabled",
                "runtime=single_gpu",
                "experiment.checkpoint_path=/tmp/dummy_full_shared_tts_family_baseline.pt",
            ],
            ["status: dry_run", "task: tts_only"],
        ),
        (
            "src.evaluate",
            [
                "task=asr_only",
                "data=librispeech_phasea_trainclean460_devclean",
                "model=factorized_asr_family_baseline",
                "trainer=phasea_asr_family_baseline_100k",
                "experiment=phasea_factorized_asr_family_baseline_clean100k_eval",
                "trainer.max_steps=0",
                "experiment.dry_run=true",
                "logging.mode=disabled",
                "runtime=single_gpu",
                "experiment.checkpoint_path=/tmp/dummy_factorized_asr_family_baseline.pt",
            ],
            ["status: dry_run", "task: asr_only"],
        ),
        (
            "src.evaluate",
            [
                "task=tts_only",
                "data=libritts_phasea_trainclean460_devclean",
                "model=factorized_tts_family_baseline",
                "trainer=phasea_tts_family_baseline_100k",
                "experiment=phasea_factorized_tts_family_baseline_clean100k_eval",
                "trainer.max_steps=0",
                "experiment.dry_run=true",
                "logging.mode=disabled",
                "runtime=single_gpu",
                "experiment.checkpoint_path=/tmp/dummy_factorized_tts_family_baseline.pt",
            ],
            ["status: dry_run", "task: tts_only"],
        ),
        (
            "src.probe",
            [
                "task=full_shared_baseline",
                "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
                "model=full_shared_baseline",
                "trainer=phasea_unified_speecht5_faithful_100k",
                "experiment=phasea_full_shared_baseline_clean100k_eval",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["stage: probe", "task: full_shared_baseline"],
        ),
        (
            "src.probe",
            [
                "task=factorized_baseline",
                "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment",
                "model=factorized_baseline",
                "trainer=phasea_unified_speecht5_faithful_100k",
                "experiment=phasea_factorized_baseline_clean100k_eval",
                "logging.mode=disabled",
                "runtime=single_gpu",
            ],
            ["stage: probe", "task: factorized_baseline"],
        ),
    ],
)
def test_entrypoints_support_current_surface(module_name: str, overrides: list[str], expected_strings: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-m", module_name, *overrides],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    for expected in expected_strings:
        assert expected in result.stdout


def test_train_direct_python_rejects_default_multi_process_runtime_contract() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "task=asr_only",
            "trainer.max_steps=0",
            "logging.mode=disabled",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "requires torchrun when runtime.nproc_per_node > 1" in result.stderr
