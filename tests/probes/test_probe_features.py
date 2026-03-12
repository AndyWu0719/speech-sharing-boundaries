import pytest
import torch

from src.probes.features import speaker_leakage_gap, summarize_latent_statistics
from src.probes.train_probe import evaluate_nearest_centroid_probe, fit_nearest_centroid_probe


def test_latent_statistics_report_expected_keys() -> None:
    features = torch.tensor([[0.0, 1.0], [1.0, 1.0], [3.0, 2.0]], dtype=torch.float32)
    speaker_ids = torch.tensor([0, 0, 1], dtype=torch.long)

    summary = summarize_latent_statistics(features, speaker_ids)

    assert set(summary) == {"feature_dim", "mean_l2_norm", "speaker_count", "between_speaker_distance"}
    assert summary["feature_dim"] == pytest.approx(2.0)
    assert summary["speaker_count"] == pytest.approx(2.0)


def test_nearest_centroid_probe_fits_linearly_separable_features() -> None:
    features = torch.tensor(
        [[0.0, 0.0], [0.1, 0.2], [4.0, 4.0], [4.2, 3.9]],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)

    probe = fit_nearest_centroid_probe(features, labels)
    metrics = evaluate_nearest_centroid_probe(probe, features, labels)

    assert metrics["accuracy"] == pytest.approx(1.0)


def test_speaker_leakage_gap_is_positive_when_za_beats_zc() -> None:
    assert speaker_leakage_gap(0.55, 0.91) == pytest.approx(0.36)
