from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import importlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
import torchaudio

from src.data.tokenizer import GraphemeTokenizer
from src.evaluation.asr_metrics import compute_cer, compute_wer


DEFAULT_TTS_MEL_BACKEND = "default"
HIFIGAN_TTS_MEL_BACKEND = "hifigan_v3_ljspeech"
SPEECHT5_TTS_MEL_BACKEND = "speecht5_tts"
DEFAULT_TTS_WAVEFORM_BACKEND = "griffin_lim"
HIFIGAN_TTS_WAVEFORM_BACKEND = "hifigan_v3_ljspeech"
SPEECHT5_TTS_WAVEFORM_BACKEND = "speecht5_hifigan"
DEFAULT_TTS_ASR_BACKEND = "torchaudio_wav2vec2_asr_base_960h"
DEBUG_TTS_ASR_BACKEND = "debug_constant_blank_asr"
TTS_EVAL_PROFILE_FAST = "fast"
TTS_EVAL_PROFILE_FULL = "full"
_TEXT_NORMALIZER = GraphemeTokenizer()
_WAVEFORM_METRIC_SAMPLE_RATE_HZ = 16_000
_MCD_MFCC_DIM = 13
_MIN_WAVEFORM_METRIC_SAMPLES = _WAVEFORM_METRIC_SAMPLE_RATE_HZ // 4


def _move_eval_module_to_device(module: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    to_method = getattr(module, "to", None)
    if callable(to_method):
        return to_method(device)
    return module


def _call_with_optional_device(fn, /, *args, device: torch.device | None, **kwargs):
    if device is None:
        return fn(*args, **kwargs)
    try:
        return fn(*args, device=device, **kwargs)
    except TypeError as error:
        if "unexpected keyword argument 'device'" not in str(error):
            raise
        return fn(*args, **kwargs)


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


def trim_reference_mels(reference: torch.Tensor, reference_lens: torch.Tensor) -> list[torch.Tensor]:
    return trim_generated_mels(reference, reference_lens)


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


def compute_mel_ssim(prediction: torch.Tensor, target: torch.Tensor) -> float:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must share the same shape for SSIM")
    if prediction.ndim != 2:
        raise ValueError("expected [time, mel] tensors for SSIM")
    try:
        from skimage.metrics import structural_similarity
    except ImportError as error:  # pragma: no cover - exercised via environment contract
        raise RuntimeError("mel SSIM requires scikit-image") from error

    prediction_np = prediction.detach().cpu().float().numpy()
    target_np = target.detach().cpu().float().numpy()
    data_min = min(float(prediction_np.min()), float(target_np.min()))
    data_max = max(float(prediction_np.max()), float(target_np.max()))
    data_range = max(data_max - data_min, 1.0)
    min_extent = min(prediction_np.shape)
    if min_extent < 3:
        return 1.0 if np.allclose(prediction_np, target_np) else 0.0
    win_size = min(7, min_extent if min_extent % 2 == 1 else min_extent - 1)
    return float(structural_similarity(prediction_np, target_np, data_range=data_range, win_size=win_size))


def compute_average_mel_ssim(predicted_mels: list[torch.Tensor], reference_mels: list[torch.Tensor]) -> float:
    if not predicted_mels or not reference_mels:
        return 0.0
    scores: list[float] = []
    for predicted, reference in zip(predicted_mels, reference_mels, strict=True):
        frame_count = max(1, min(predicted.shape[0], reference.shape[0]))
        mel_bins = max(1, min(predicted.shape[1], reference.shape[1]))
        scores.append(compute_mel_ssim(predicted[:frame_count, :mel_bins], reference[:frame_count, :mel_bins]))
    return float(sum(scores) / len(scores))


def _griffin_lim_inverse_mel_kwargs(
    *,
    mel_backend_name: str,
    sample_rate_hz: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
) -> dict[str, object]:
    if mel_backend_name == DEFAULT_TTS_MEL_BACKEND:
        return {
            "f_min": 0.0,
            "f_max": None,
            "norm": None,
            "mel_scale": "htk",
        }
    if mel_backend_name == HIFIGAN_TTS_MEL_BACKEND:
        expected = {
            "sample_rate_hz": 22_050,
            "n_fft": 1024,
            "hop_length": 256,
            "win_length": 1024,
            "n_mels": 80,
        }
        actual = {
            "sample_rate_hz": sample_rate_hz,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "win_length": win_length,
            "n_mels": n_mels,
        }
        if actual != expected:
            raise ValueError(
                "Mel backend 'hifigan_v3_ljspeech' requires "
                f"{expected}, but received {actual}"
            )
        return {
            "f_min": 0.0,
            "f_max": 8000.0,
            "norm": "slaney",
            "mel_scale": "slaney",
        }
    if mel_backend_name == SPEECHT5_TTS_MEL_BACKEND:
        raise ValueError(
            "Mel backend 'speecht5_tts' should use waveform backend 'speecht5_hifigan' rather than Griffin-Lim"
        )
    raise ValueError(f"Unsupported TTS mel backend: {mel_backend_name}")


def log_mel_to_waveform(
    log_mel: torch.Tensor,
    sample_rate_hz: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    mel_backend_name: str = DEFAULT_TTS_MEL_BACKEND,
    waveform_backend_name: str = DEFAULT_TTS_WAVEFORM_BACKEND,
    device: torch.device | None = None,
    speecht5_local_files_only: bool = True,
    speecht5_cache_dir: str | None = None,
) -> torch.Tensor:
    resolved_device = torch.device("cpu") if device is None else device
    if waveform_backend_name == HIFIGAN_TTS_WAVEFORM_BACKEND:
        if mel_backend_name != HIFIGAN_TTS_MEL_BACKEND:
            raise ValueError(
                "Waveform backend 'hifigan_v3_ljspeech' requires mel backend 'hifigan_v3_ljspeech'"
            )
        vocoder = _move_eval_module_to_device(_load_hifigan_v3_ljspeech_vocoder(), resolved_device)
        mel = log_mel.transpose(0, 1).unsqueeze(0).detach().to(resolved_device)
        waveform = vocoder(mel).detach().cpu()
        if waveform.ndim == 3:
            waveform = waveform.squeeze(0)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        return waveform
    if waveform_backend_name == SPEECHT5_TTS_WAVEFORM_BACKEND:
        if mel_backend_name != SPEECHT5_TTS_MEL_BACKEND:
            raise ValueError(
                "Waveform backend 'speecht5_hifigan' requires mel backend 'speecht5_tts'"
            )
        vocoder = _move_eval_module_to_device(
            _load_speecht5_hifigan_vocoder(
                local_files_only=speecht5_local_files_only,
                cache_dir=speecht5_cache_dir,
            ),
            resolved_device,
        )
        waveform = vocoder(log_mel.unsqueeze(0).detach().to(resolved_device)).detach().cpu()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        return waveform

    if waveform_backend_name != DEFAULT_TTS_WAVEFORM_BACKEND:
        raise ValueError(f"Unsupported TTS waveform backend: {waveform_backend_name}")

    inverse_kwargs = _griffin_lim_inverse_mel_kwargs(
        mel_backend_name=mel_backend_name,
        sample_rate_hz=sample_rate_hz,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
    )
    mel = log_mel.transpose(0, 1).exp().clamp_min(1.0e-5).cpu()
    min_griffin_lim_frames = max(5, math.ceil(win_length / hop_length) + 1)
    if mel.shape[-1] < min_griffin_lim_frames:
        mel = torch.nn.functional.pad(mel, (0, min_griffin_lim_frames - mel.shape[-1]), mode="replicate")
    inverse_mel = torchaudio.transforms.InverseMelScale(
        n_stft=n_fft // 2 + 1,
        n_mels=n_mels,
        sample_rate=sample_rate_hz,
        f_min=inverse_kwargs["f_min"],
        f_max=inverse_kwargs["f_max"],
        norm=inverse_kwargs["norm"],
        mel_scale=inverse_kwargs["mel_scale"],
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


def render_mels_to_waveforms(
    trimmed_mels: list[torch.Tensor],
    sample_rate_hz: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    mel_backend_name: str = DEFAULT_TTS_MEL_BACKEND,
    waveform_backend_name: str = DEFAULT_TTS_WAVEFORM_BACKEND,
    device: torch.device | None = None,
    max_batch_size: int | None = None,
    speecht5_local_files_only: bool = True,
    speecht5_cache_dir: str | None = None,
) -> list[torch.Tensor]:
    if not trimmed_mels:
        return []

    if waveform_backend_name in {HIFIGAN_TTS_WAVEFORM_BACKEND, SPEECHT5_TTS_WAVEFORM_BACKEND}:
        resolved_device = torch.device("cpu") if device is None else device
        if waveform_backend_name == HIFIGAN_TTS_WAVEFORM_BACKEND:
            if mel_backend_name != HIFIGAN_TTS_MEL_BACKEND:
                raise ValueError(
                    "Waveform backend 'hifigan_v3_ljspeech' requires mel backend 'hifigan_v3_ljspeech'"
                )
            vocoder = _move_eval_module_to_device(_load_hifigan_v3_ljspeech_vocoder(), resolved_device)
            batch_transform = lambda mel_batch: mel_batch.transpose(1, 2)
        else:
            if mel_backend_name != SPEECHT5_TTS_MEL_BACKEND:
                raise ValueError(
                    "Waveform backend 'speecht5_hifigan' requires mel backend 'speecht5_tts'"
                )
            vocoder = _move_eval_module_to_device(
                _load_speecht5_hifigan_vocoder(
                    local_files_only=speecht5_local_files_only,
                    cache_dir=speecht5_cache_dir,
                ),
                resolved_device,
            )
            batch_transform = lambda mel_batch: mel_batch

        rendered: list[torch.Tensor | None] = [None] * len(trimmed_mels)
        grouped_indices: dict[int, list[tuple[int, torch.Tensor]]] = {}
        for index, mel in enumerate(trimmed_mels):
            grouped_indices.setdefault(int(mel.shape[0]), []).append((index, mel))

        with torch.no_grad():
            for group in grouped_indices.values():
                resolved_batch_size = len(group) if max_batch_size in (None, "", "null") else max(1, int(max_batch_size))
                for chunk_start in range(0, len(group), resolved_batch_size):
                    chunk = group[chunk_start : chunk_start + resolved_batch_size]
                    mel_batch = torch.stack([mel for _, mel in chunk], dim=0).detach().to(resolved_device)
                    waveform_batch = vocoder(batch_transform(mel_batch)).detach().cpu()
                    if waveform_batch.ndim == 1:
                        waveform_batch = waveform_batch.unsqueeze(0)
                    for batch_index, (original_index, _) in enumerate(chunk):
                        sample_waveform = waveform_batch[batch_index]
                        if sample_waveform.ndim == 1:
                            sample_waveform = sample_waveform.unsqueeze(0)
                        rendered[original_index] = sample_waveform

        return [waveform for waveform in rendered if waveform is not None]

    return [
        log_mel_to_waveform(
            mel,
            sample_rate_hz=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            mel_backend_name=mel_backend_name,
            waveform_backend_name=waveform_backend_name,
            device=device,
            speecht5_local_files_only=speecht5_local_files_only,
            speecht5_cache_dir=speecht5_cache_dir,
        )
        for mel in trimmed_mels
    ]


def summarize_tts_intelligibility(references: list[str], hypotheses: list[str], backend_name: str) -> dict[str, object]:
    normalized_references = [_TEXT_NORMALIZER.normalize(text) for text in references]
    normalized_hypotheses = [_TEXT_NORMALIZER.normalize(text) for text in hypotheses]
    return {
        "tts_asr_backend": backend_name,
        "tts_asr_wer": compute_wer(normalized_references, normalized_hypotheses),
        "tts_asr_cer": compute_cer(normalized_references, normalized_hypotheses),
    }


def prefix_tts_summary_keys(summary: dict[str, object], prefix: str) -> dict[str, object]:
    return {f"{prefix}_{key}": value for key, value in summary.items()}


def _decode_torchaudio_ctc_tokens(token_ids: list[int], labels: tuple[str, ...]) -> str:
    blank_id = 0
    collapsed: list[str] = []
    previous = None
    for token_id in token_ids:
        if token_id == blank_id:
            previous = None
            continue
        if token_id != previous:
            label = labels[token_id]
            collapsed.append(" " if label == "|" else label.lower())
        previous = token_id
    return "".join(collapsed)


@lru_cache(maxsize=1)
def _load_torchaudio_wav2vec2_backend() -> tuple[torch.nn.Module, int, tuple[str, ...]]:
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().eval()
    return model, int(bundle.sample_rate), tuple(bundle.get_labels())


@lru_cache(maxsize=1)
def _load_hifigan_v3_ljspeech_vocoder() -> torch.nn.Module:
    try:
        from torchaudio.prototype import pipelines as prototype_pipelines
    except ImportError as error:  # pragma: no cover - depends on torchaudio install
        raise RuntimeError(
            "TTS waveform backend 'hifigan_v3_ljspeech' requires torchaudio prototype pipelines in conda env "
            "'unified-asr-tts'."
        ) from error
    return prototype_pipelines.HIFIGAN_VOCODER_V3_LJSPEECH.get_vocoder().eval()


@lru_cache(maxsize=1)
def _load_speecht5_hifigan_vocoder(
    *,
    local_files_only: bool = True,
    cache_dir: str | None = None,
) -> torch.nn.Module:
    try:
        from transformers import SpeechT5HifiGan
    except ImportError as error:  # pragma: no cover - depends on transformers install
        raise RuntimeError(
            "TTS waveform backend 'speecht5_hifigan' requires transformers in conda env 'unified-asr-tts'."
        ) from error
    return SpeechT5HifiGan.from_pretrained(
        "microsoft/speecht5_hifigan",
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    ).eval()


def transcribe_waveforms_with_asr_backend(
    waveforms: list[torch.Tensor],
    sample_rate_hz: int,
    backend_name: str = DEFAULT_TTS_ASR_BACKEND,
    device: torch.device | None = None,
    batch_size: int = 8,
) -> list[str]:
    if backend_name == DEBUG_TTS_ASR_BACKEND:
        return ["" for _ in waveforms]
    if backend_name != DEFAULT_TTS_ASR_BACKEND:
        raise ValueError(f"Unsupported TTS ASR backend: {backend_name}")

    model, backend_sample_rate_hz, labels = _load_torchaudio_wav2vec2_backend()
    resolved_device = torch.device("cpu") if device is None else device
    model = _move_eval_module_to_device(model, resolved_device)
    prepared_waveforms: list[torch.Tensor] = []
    for waveform in waveforms:
        mono = waveform.detach()
        if mono.ndim == 2:
            mono = mono.mean(dim=0)
        if sample_rate_hz != backend_sample_rate_hz:
            mono = torchaudio.functional.resample(mono, sample_rate_hz, backend_sample_rate_hz)
        prepared_waveforms.append(mono)

    if not prepared_waveforms:
        return []

    if batch_size <= 0:
        raise ValueError(f"TTS intelligibility ASR batch_size must be positive, received {batch_size}")

    hypotheses: list[str] = []
    with torch.no_grad():
        for start_index in range(0, len(prepared_waveforms), batch_size):
            batch_waveforms = prepared_waveforms[start_index : start_index + batch_size]
            padded_waveforms = pad_sequence(batch_waveforms, batch_first=True).to(resolved_device)
            emissions, _ = model(padded_waveforms)
            for emission in emissions:
                token_ids = emission.argmax(dim=-1).cpu().tolist()
                hypotheses.append(_TEXT_NORMALIZER.normalize(_decode_torchaudio_ctc_tokens(token_ids, labels)))
    return hypotheses


def _load_metric_dependency(module_name: str, install_name: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as error:  # pragma: no cover - exercised via explicit missing-dependency tests
        raise RuntimeError(
            f"TTS waveform metrics require '{install_name}' in conda env 'unified-asr-tts'. "
            f"Install with: conda run -n unified-asr-tts python -m pip install {install_name}"
        ) from error


def _prepare_waveform_for_metrics(
    waveform: torch.Tensor,
    sample_rate_hz: int,
    target_sample_rate_hz: int = _WAVEFORM_METRIC_SAMPLE_RATE_HZ,
) -> torch.Tensor:
    mono = waveform.detach().cpu().float()
    if mono.ndim == 2:
        mono = mono.mean(dim=0)
    if sample_rate_hz != target_sample_rate_hz:
        mono = torchaudio.functional.resample(mono, sample_rate_hz, target_sample_rate_hz)
    return mono


def _align_metric_waveforms(
    predicted_waveform: torch.Tensor,
    reference_waveform: torch.Tensor,
    sample_rate_hz: int,
    target_sample_rate_hz: int = _WAVEFORM_METRIC_SAMPLE_RATE_HZ,
) -> tuple[torch.Tensor, torch.Tensor]:
    predicted = _prepare_waveform_for_metrics(
        predicted_waveform,
        sample_rate_hz=sample_rate_hz,
        target_sample_rate_hz=target_sample_rate_hz,
    )
    reference = _prepare_waveform_for_metrics(
        reference_waveform,
        sample_rate_hz=sample_rate_hz,
        target_sample_rate_hz=target_sample_rate_hz,
    )
    aligned_length = max(1, min(predicted.numel(), reference.numel()))
    predicted = predicted[:aligned_length]
    reference = reference[:aligned_length]
    if aligned_length < _MIN_WAVEFORM_METRIC_SAMPLES:
        pad_width = _MIN_WAVEFORM_METRIC_SAMPLES - aligned_length
        predicted = torch.nn.functional.pad(predicted, (0, pad_width))
        reference = torch.nn.functional.pad(reference, (0, pad_width))
    return predicted, reference


def _align_prepared_metric_waveforms(
    predicted_waveform: torch.Tensor,
    prepared_reference_waveform: torch.Tensor,
    sample_rate_hz: int,
    target_sample_rate_hz: int = _WAVEFORM_METRIC_SAMPLE_RATE_HZ,
) -> tuple[torch.Tensor, torch.Tensor]:
    predicted = _prepare_waveform_for_metrics(
        predicted_waveform,
        sample_rate_hz=sample_rate_hz,
        target_sample_rate_hz=target_sample_rate_hz,
    )
    reference = prepared_reference_waveform.detach().cpu().float()
    aligned_length = max(1, min(predicted.numel(), reference.numel()))
    predicted = predicted[:aligned_length]
    reference = reference[:aligned_length]
    if aligned_length < _MIN_WAVEFORM_METRIC_SAMPLES:
        pad_width = _MIN_WAVEFORM_METRIC_SAMPLES - aligned_length
        predicted = torch.nn.functional.pad(predicted, (0, pad_width))
        reference = torch.nn.functional.pad(reference, (0, pad_width))
    return predicted, reference


def _compute_mfcc_frames(
    waveform: torch.Tensor,
    sample_rate_hz: int,
    n_mfcc: int = _MCD_MFCC_DIM,
) -> torch.Tensor:
    transform = torchaudio.transforms.MFCC(
        sample_rate=sample_rate_hz,
        n_mfcc=n_mfcc,
        melkwargs={
            "n_fft": 1024,
            "hop_length": 256,
            "win_length": 1024,
            "n_mels": 40,
            "center": True,
            "power": 2.0,
        },
    )
    features = transform(waveform.unsqueeze(0)).squeeze(0).transpose(0, 1)
    if features.shape[1] > 1:
        return features[:, 1:]
    return features


def _compute_mcd_from_aligned_metric_waveforms(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    sample_rate_hz: int,
) -> float:
    predicted_frames = _compute_mfcc_frames(predicted, sample_rate_hz=sample_rate_hz)
    reference_frames = _compute_mfcc_frames(reference, sample_rate_hz=sample_rate_hz)
    if predicted_frames.numel() == 0 or reference_frames.numel() == 0:
        return 0.0

    predicted_np = predicted_frames.numpy()
    reference_np = reference_frames.numpy()
    deltas = predicted_np[:, None, :] - reference_np[None, :, :]
    euclidean_cost = np.linalg.norm(deltas, axis=2)
    average_distance = _dtw_average_distance(euclidean_cost)
    return float((10.0 / np.log(10.0)) * np.sqrt(2.0) * average_distance)


def _dtw_average_distance(cost_matrix: np.ndarray) -> float:
    time_steps, ref_steps = cost_matrix.shape
    total_cost = np.full((time_steps + 1, ref_steps + 1), np.inf, dtype=np.float64)
    path_length = np.zeros((time_steps + 1, ref_steps + 1), dtype=np.int64)
    total_cost[0, 0] = 0.0

    for time_index in range(1, time_steps + 1):
        for ref_index in range(1, ref_steps + 1):
            predecessors = (
                (total_cost[time_index - 1, ref_index], path_length[time_index - 1, ref_index]),
                (total_cost[time_index, ref_index - 1], path_length[time_index, ref_index - 1]),
                (total_cost[time_index - 1, ref_index - 1], path_length[time_index - 1, ref_index - 1]),
            )
            best_cost, best_path_length = min(predecessors, key=lambda item: item[0])
            total_cost[time_index, ref_index] = cost_matrix[time_index - 1, ref_index - 1] + best_cost
            path_length[time_index, ref_index] = best_path_length + 1

    final_path_length = max(int(path_length[time_steps, ref_steps]), 1)
    return float(total_cost[time_steps, ref_steps] / final_path_length)


def compute_mcd(
    predicted_waveform: torch.Tensor,
    reference_waveform: torch.Tensor,
    sample_rate_hz: int,
    target_sample_rate_hz: int = _WAVEFORM_METRIC_SAMPLE_RATE_HZ,
    prepared_reference_waveform_for_metrics: torch.Tensor | None = None,
) -> float:
    if prepared_reference_waveform_for_metrics is None:
        predicted, reference = _align_metric_waveforms(
            predicted_waveform,
            reference_waveform,
            sample_rate_hz=sample_rate_hz,
            target_sample_rate_hz=target_sample_rate_hz,
        )
    else:
        predicted, reference = _align_prepared_metric_waveforms(
            predicted_waveform,
            prepared_reference_waveform=prepared_reference_waveform_for_metrics,
            sample_rate_hz=sample_rate_hz,
            target_sample_rate_hz=target_sample_rate_hz,
        )
    return _compute_mcd_from_aligned_metric_waveforms(
        predicted,
        reference,
        sample_rate_hz=target_sample_rate_hz,
    )


def prepare_reference_waveforms_for_objective_metrics(
    reference_waveforms: list[torch.Tensor],
    sample_rate_hz: int,
    target_sample_rate_hz: int = _WAVEFORM_METRIC_SAMPLE_RATE_HZ,
) -> list[torch.Tensor]:
    return [
        _prepare_waveform_for_metrics(
            waveform,
            sample_rate_hz=sample_rate_hz,
            target_sample_rate_hz=target_sample_rate_hz,
        )
        for waveform in reference_waveforms
    ]


def compute_waveform_objective_metrics(
    predicted_waveforms: list[torch.Tensor],
    reference_waveforms: list[torch.Tensor],
    sample_rate_hz: int,
    target_sample_rate_hz: int = _WAVEFORM_METRIC_SAMPLE_RATE_HZ,
    prepared_reference_waveforms_for_metrics: list[torch.Tensor] | None = None,
    num_workers: int | None = None,
    progress_callback=None,
) -> dict[str, float]:
    if prepared_reference_waveforms_for_metrics is not None and len(prepared_reference_waveforms_for_metrics) != len(reference_waveforms):
        raise ValueError("prepared_reference_waveforms_for_metrics must align with reference_waveforms")

    metric_inputs: list[tuple[np.ndarray, np.ndarray, int]] = []

    for index, (predicted_waveform, reference_waveform) in enumerate(
        zip(predicted_waveforms, reference_waveforms, strict=True)
    ):
        prepared_reference = None if prepared_reference_waveforms_for_metrics is None else prepared_reference_waveforms_for_metrics[index]
        if prepared_reference is None:
            predicted, reference = _align_metric_waveforms(
                predicted_waveform,
                reference_waveform,
                sample_rate_hz=sample_rate_hz,
                target_sample_rate_hz=target_sample_rate_hz,
            )
        else:
            predicted, reference = _align_prepared_metric_waveforms(
                predicted_waveform,
                prepared_reference_waveform=prepared_reference,
                sample_rate_hz=sample_rate_hz,
                target_sample_rate_hz=target_sample_rate_hz,
            )
        metric_inputs.append(
            (
                predicted.numpy().astype(np.float32),
                reference.numpy().astype(np.float32),
                target_sample_rate_hz,
            )
        )

    resolved_num_workers = _resolve_waveform_metric_workers(metric_inputs, num_workers)
    chunksize = _resolve_waveform_metric_chunksize(metric_inputs, resolved_num_workers)
    progress_every = _resolve_waveform_metric_progress_interval(metric_inputs)
    metric_scores: list[tuple[float, float, float, float]] = []
    if resolved_num_workers == 1:
        for index, item in enumerate(metric_inputs, start=1):
            metric_scores.append(_compute_single_waveform_metric_bundle(item))
            if progress_callback is not None and (index == len(metric_inputs) or index % progress_every == 0):
                progress_callback(index, len(metric_inputs))
    else:
        with ProcessPoolExecutor(
            max_workers=resolved_num_workers,
            mp_context=mp.get_context("spawn"),
        ) as executor:
            for index, score in enumerate(
                executor.map(_compute_single_waveform_metric_bundle, metric_inputs, chunksize=chunksize),
                start=1,
            ):
                metric_scores.append(score)
                if progress_callback is not None and (index == len(metric_inputs) or index % progress_every == 0):
                    progress_callback(index, len(metric_inputs))

    pesq_scores = [item[0] for item in metric_scores]
    stoi_scores = [item[1] for item in metric_scores]
    estoi_scores = [item[2] for item in metric_scores]
    mcd_scores = [item[3] for item in metric_scores]

    return {
        "tts_waveform_pesq": float(sum(pesq_scores) / len(pesq_scores)),
        "tts_stoi": float(sum(stoi_scores) / len(stoi_scores)),
        "tts_estoi": float(sum(estoi_scores) / len(estoi_scores)),
        "tts_mcd": float(sum(mcd_scores) / len(mcd_scores)),
    }


def summarize_generated_tts_outputs(
    predicted_mels: list[torch.Tensor],
    reference_mels: list[torch.Tensor],
    references: list[str],
    sample_rate_hz: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    mel_backend_name: str = DEFAULT_TTS_MEL_BACKEND,
    waveform_backend_name: str = DEFAULT_TTS_WAVEFORM_BACKEND,
    asr_backend_name: str = DEFAULT_TTS_ASR_BACKEND,
    eval_profile: str = TTS_EVAL_PROFILE_FULL,
    reference_waveforms: list[torch.Tensor] | None = None,
    prepared_reference_waveforms_for_metrics: list[torch.Tensor] | None = None,
    device: torch.device | None = None,
    asr_batch_size: int = 8,
    waveform_metric_workers: int | None = None,
    waveform_render_batch_size: int | None = None,
    progress_callback=None,
    speecht5_local_files_only: bool = True,
    speecht5_cache_dir: str | None = None,
) -> dict[str, object]:
    if eval_profile not in (TTS_EVAL_PROFILE_FAST, TTS_EVAL_PROFILE_FULL):
        raise ValueError(f"Unsupported TTS eval profile: {eval_profile}")

    def _emit_progress(
        stage_name: str,
        *,
        event: str,
        stage_elapsed_sec: float | None = None,
        **extra: float | str,
    ) -> None:
        if progress_callback is None:
            return
        payload: dict[str, float | str] = {"event": event}
        if stage_elapsed_sec is not None:
            payload["stage_elapsed_sec"] = float(stage_elapsed_sec)
        payload.update(extra)
        progress_callback(stage_name, payload)

    stage_started_at = perf_counter()
    _emit_progress("render_predicted_waveforms", event="start")
    predicted_waveforms = _call_with_optional_device(
        render_mels_to_waveforms,
        predicted_mels,
        sample_rate_hz=sample_rate_hz,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        mel_backend_name=mel_backend_name,
        waveform_backend_name=waveform_backend_name,
        device=device,
        max_batch_size=waveform_render_batch_size,
        speecht5_local_files_only=speecht5_local_files_only,
        speecht5_cache_dir=speecht5_cache_dir,
    )
    _emit_progress("render_predicted_waveforms", event="done", stage_elapsed_sec=perf_counter() - stage_started_at)

    if eval_profile == TTS_EVAL_PROFILE_FULL and reference_waveforms is None:
        stage_started_at = perf_counter()
        _emit_progress("render_reference_waveforms", event="start")
        reference_waveforms = _call_with_optional_device(
            render_mels_to_waveforms,
            reference_mels,
            sample_rate_hz=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            mel_backend_name=mel_backend_name,
            waveform_backend_name=waveform_backend_name,
            device=device,
            max_batch_size=waveform_render_batch_size,
            speecht5_local_files_only=speecht5_local_files_only,
            speecht5_cache_dir=speecht5_cache_dir,
        )
        _emit_progress("render_reference_waveforms", event="done", stage_elapsed_sec=perf_counter() - stage_started_at)

    stage_started_at = perf_counter()
    _emit_progress("asr_intelligibility", event="start")
    hypotheses = _call_with_optional_device(
        transcribe_waveforms_with_asr_backend,
        predicted_waveforms,
        sample_rate_hz=sample_rate_hz,
        backend_name=asr_backend_name,
        device=device,
        batch_size=asr_batch_size,
    )
    _emit_progress("asr_intelligibility", event="done", stage_elapsed_sec=perf_counter() - stage_started_at)
    summary = summarize_tts_intelligibility(references, hypotheses, backend_name=asr_backend_name)
    summary["tts_mel_ssim"] = compute_average_mel_ssim(predicted_mels, reference_mels)
    summary["tts_waveform_backend"] = waveform_backend_name
    summary["tts_eval_profile"] = eval_profile
    if eval_profile == TTS_EVAL_PROFILE_FULL:
        if reference_waveforms is None:
            raise ValueError("Full TTS eval requires reference waveforms")
        stage_started_at = perf_counter()
        _emit_progress("waveform_metrics", event="start")
        summary.update(
            compute_waveform_objective_metrics(
                predicted_waveforms=predicted_waveforms,
                reference_waveforms=reference_waveforms,
                sample_rate_hz=sample_rate_hz,
                prepared_reference_waveforms_for_metrics=prepared_reference_waveforms_for_metrics,
                num_workers=waveform_metric_workers,
                progress_callback=lambda completed, total: _emit_progress(
                    "waveform_metrics",
                    event="progress",
                    waveform_metric_completed_examples=float(completed),
                    waveform_metric_total_examples=float(total),
                ),
            )
        )
        _emit_progress("waveform_metrics", event="done", stage_elapsed_sec=perf_counter() - stage_started_at)
    _emit_progress("summary_complete", event="done")
    return summary


def _resolve_waveform_metric_workers(
    metric_inputs: list[tuple[np.ndarray, np.ndarray, int]],
    num_workers: int | None,
) -> int:
    if len(metric_inputs) <= 1:
        return 1
    if num_workers is not None:
        return max(1, int(num_workers))
    cpu_count = os.cpu_count() or 1
    return max(1, min(len(metric_inputs), cpu_count, 32))


def _resolve_waveform_metric_chunksize(
    metric_inputs: list[tuple[np.ndarray, np.ndarray, int]],
    num_workers: int,
) -> int:
    if len(metric_inputs) <= 1:
        return 1
    return max(1, len(metric_inputs) // max(1, num_workers * 8))


def _resolve_waveform_metric_progress_interval(
    metric_inputs: list[tuple[np.ndarray, np.ndarray, int]],
) -> int:
    if len(metric_inputs) <= 20:
        return 1
    return max(1, len(metric_inputs) // 20)


def _compute_single_waveform_metric_bundle(
    metric_input: tuple[np.ndarray, np.ndarray, int]
) -> tuple[float, float, float, float]:
    predicted_np, reference_np, target_sample_rate_hz = metric_input
    pesq_module = _load_metric_dependency("pesq", "pesq")
    pystoi_module = _load_metric_dependency("pystoi", "pystoi")

    try:
        pesq_value = float(pesq_module.pesq(target_sample_rate_hz, reference_np, predicted_np, "wb"))
    except Exception:
        pesq_value = 0.0
    try:
        stoi_value = float(pystoi_module.stoi(reference_np, predicted_np, target_sample_rate_hz, extended=False))
    except Exception:
        stoi_value = 0.0
    try:
        estoi_value = float(pystoi_module.stoi(reference_np, predicted_np, target_sample_rate_hz, extended=True))
    except Exception:
        estoi_value = 0.0

    predicted_tensor = torch.from_numpy(predicted_np)
    reference_tensor = torch.from_numpy(reference_np)
    mcd_value = _compute_mcd_from_aligned_metric_waveforms(
        predicted_tensor,
        reference_tensor,
        sample_rate_hz=target_sample_rate_hz,
    )
    return (
        0.0 if not np.isfinite(pesq_value) else pesq_value,
        0.0 if not np.isfinite(stoi_value) else stoi_value,
        0.0 if not np.isfinite(estoi_value) else estoi_value,
        mcd_value,
    )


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
    mel_backend_name: str = DEFAULT_TTS_MEL_BACKEND,
    waveform_backend_name: str = DEFAULT_TTS_WAVEFORM_BACKEND,
    device: torch.device | None = None,
    speecht5_local_files_only: bool = True,
    speecht5_cache_dir: str | None = None,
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
            mel_backend_name=mel_backend_name,
            waveform_backend_name=waveform_backend_name,
            device=device,
            speecht5_local_files_only=speecht5_local_files_only,
            speecht5_cache_dir=speecht5_cache_dir,
        )
        torchaudio.save(str(base_name.with_suffix(".wav")), waveform, sample_rate_hz)
        torch.save({"log_mel": mel}, base_name.with_suffix(".pt"))
        manifest.append({"utterance_id": utterance_id, "frames": int(mel.shape[0])})
        saved += 1

    (artifact_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return saved
