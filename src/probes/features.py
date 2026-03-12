import torch


def summarize_latent_statistics(features: torch.Tensor, speaker_ids: torch.Tensor) -> dict[str, float]:
    if features.ndim != 2:
        raise ValueError("features must have shape [num_examples, feature_dim]")
    if speaker_ids.ndim != 1:
        raise ValueError("speaker_ids must have shape [num_examples]")
    if features.shape[0] != speaker_ids.shape[0]:
        raise ValueError("features and speaker_ids must align")

    unique_speakers = torch.unique(speaker_ids)
    centroids = []
    for speaker_id in unique_speakers:
        speaker_features = features[speaker_ids == speaker_id]
        centroids.append(speaker_features.mean(dim=0))

    centroid_stack = torch.stack(centroids)
    mean_l2_norm = torch.norm(features, dim=1).mean().item()
    between_speaker_distance = torch.pdist(centroid_stack, p=2).mean().item() if centroid_stack.shape[0] > 1 else 0.0

    return {
        "feature_dim": float(features.shape[1]),
        "mean_l2_norm": float(mean_l2_norm),
        "speaker_count": float(unique_speakers.numel()),
        "between_speaker_distance": float(between_speaker_distance),
    }


def speaker_leakage_gap(zc_probe_accuracy: float, za_probe_accuracy: float) -> float:
    return za_probe_accuracy - zc_probe_accuracy
