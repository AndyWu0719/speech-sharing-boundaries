from dataclasses import dataclass
import json
from pathlib import Path

import torch
import torchaudio


def compute_mel_l1(prediction: torch.Tensor, target: torch.Tensor, mel_lens: torch.Tensor) -> float:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must share the same shape")

    if prediction.ndim != 3:
        raise ValueError("expected [batch, time, mel] tensors")

    max_frames = prediction.shape[1]
    frame_mask = torch.arange(max_frames, device=prediction.device).unsqueeze(0) < mel_lens.unsqueeze(1)
    value_mask = frame_mask.unsqueeze(-1).expand_as(prediction)
    masked_error = torch.abs(prediction - target) * value_mask
    denominator = value_mask.sum().item()
    if denominator == 0:
        return 0.0
    return masked_error.sum().item() / denominator


@dataclass(frozen=True)
class TTSUsabilityStats:
    finite_output_rate: float
    non_silent_rate: float
    duration_ratio_median: float
    collapsed_output_rate: float


def trim_generated_mels(prediction: torch.Tensor, predicted_lens: torch.Tensor) -> list[torch.Tensor]:
    trimmed: list[torch.Tensor] = []
    for mel, length in zip(prediction, predicted_lens, strict=True):
        trimmed.append(mel[: max(1, int(length.item()))].detach().cpu())
    return trimmed


def compute_finite_output_rate(trimmed_mels: list[torch.Tensor]) -> float:
    if not trimmed_mels:
        return 0.0
    return sum(1 for mel in trimmed_mels if torch.isfinite(mel).all()) / len(trimmed_mels)


def compute_non_silent_rate(trimmed_mels: list[torch.Tensor], threshold: float = 1.0e-3) -> float:
    if not trimmed_mels:
        return 0.0
    return sum(1 for mel in trimmed_mels if mel.abs().mean().item() > threshold) / len(trimmed_mels)


def compute_duration_ratio_median(predicted_lens: torch.Tensor, reference_lens: torch.Tensor) -> float:
    if predicted_lens.numel() == 0:
        return 0.0
    ratios = predicted_lens.float() / reference_lens.float().clamp_min(1.0)
    return float(ratios.median().item())


def compute_collapsed_output_rate(
    trimmed_mels: list[torch.Tensor],
    diff_threshold: float = 1.0e-3,
    std_threshold: float = 1.0e-3,
) -> float:
    if not trimmed_mels:
        return 0.0

    collapsed = 0
    for mel in trimmed_mels:
        if mel.shape[0] < 2:
            collapsed += 1
            continue
        frame_diff = (mel[1:] - mel[:-1]).abs().mean().item()
        temporal_std = mel.std(dim=0).mean().item()
        if frame_diff < diff_threshold or temporal_std < std_threshold:
            collapsed += 1
    return collapsed / len(trimmed_mels)


def summarize_tts_usability(prediction: torch.Tensor, predicted_lens: torch.Tensor, reference_lens: torch.Tensor) -> TTSUsabilityStats:
    trimmed_mels = trim_generated_mels(prediction, predicted_lens)
    return TTSUsabilityStats(
        finite_output_rate=compute_finite_output_rate(trimmed_mels),
        non_silent_rate=compute_non_silent_rate(trimmed_mels),
        duration_ratio_median=compute_duration_ratio_median(predicted_lens, reference_lens),
        collapsed_output_rate=compute_collapsed_output_rate(trimmed_mels),
    )


def log_mel_to_waveform(
    log_mel: torch.Tensor,
    sample_rate_hz: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
) -> torch.Tensor:
    mel = log_mel.transpose(0, 1).exp().clamp_min(1.0e-5).cpu()
    inverse_mel = torchaudio.transforms.InverseMelScale(
        n_stft=n_fft // 2 + 1,
        n_mels=n_mels,
        sample_rate=sample_rate_hz,
    )
    griffin_lim = torchaudio.transforms.GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        power=2.0,
    )
    spectrogram = inverse_mel(mel)
    waveform = griffin_lim(spectrogram).unsqueeze(0)
    return waveform


def save_tts_artifacts(
    trimmed_mels: list[torch.Tensor],
    utterance_ids: list[str],
    artifact_root: Path,
    sample_rate_hz: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    limit: int,
) -> int:
    artifact_root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    saved = 0

    for utterance_id, mel in zip(utterance_ids[:limit], trimmed_mels[:limit], strict=True):
        base_name = artifact_root / utterance_id
        waveform = log_mel_to_waveform(
            mel,
            sample_rate_hz=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
        )
        torchaudio.save(str(base_name.with_suffix(".wav")), waveform, sample_rate_hz)
        torch.save({"log_mel": mel}, base_name.with_suffix(".pt"))
        manifest.append({"utterance_id": utterance_id, "frames": int(mel.shape[0])})
        saved += 1

    (artifact_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return saved
