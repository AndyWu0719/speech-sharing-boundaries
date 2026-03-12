from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class NearestCentroidProbe:
    centroids: torch.Tensor
    label_order: torch.Tensor


def fit_nearest_centroid_probe(features: torch.Tensor, labels: torch.Tensor) -> NearestCentroidProbe:
    unique_labels = torch.unique(labels)
    centroids = []
    for label in unique_labels:
        centroids.append(features[labels == label].mean(dim=0))
    return NearestCentroidProbe(centroids=torch.stack(centroids), label_order=unique_labels)


def evaluate_nearest_centroid_probe(
    probe: NearestCentroidProbe,
    features: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float]:
    distances = torch.cdist(features, probe.centroids)
    predictions = probe.label_order[distances.argmin(dim=1)]
    accuracy = (predictions == labels).float().mean().item()
    return {"accuracy": float(accuracy)}
