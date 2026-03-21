from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F
import torchaudio


DEFAULT_SPEAKER_EMBEDDING_BACKEND = "wavlm_base_plus_sv"
DEBUG_SPEAKER_EMBEDDING_BACKEND = "debug_constant"
MIN_WAVLM_SPEAKER_EMBEDDING_SAMPLES = 6400


@lru_cache(maxsize=1)
def _load_wavlm_base_plus_sv_backend():
    try:
        from transformers import AutoFeatureExtractor, WavLMForXVector
    except ImportError as error:  # pragma: no cover - depends on transformers install
        raise RuntimeError(
            "Continuous speaker embeddings require transformers in conda env 'unified-asr-tts'."
        ) from error

    feature_extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()
    return feature_extractor, model


def compute_continuous_speaker_embeddings(
    *,
    ref_audio: torch.Tensor,
    ref_audio_lens: torch.Tensor | None,
    sample_rate_hz: int,
    backend_name: str,
    target_dim: int,
    device: torch.device,
) -> torch.Tensor:
    if backend_name == DEBUG_SPEAKER_EMBEDDING_BACKEND:
        summary = ref_audio.mean(dim=1, keepdim=True)
        return summary.repeat(1, target_dim).to(device)

    if backend_name != DEFAULT_SPEAKER_EMBEDDING_BACKEND:
        raise ValueError(f"Unsupported TTS speaker embedding backend: {backend_name}")
    if ref_audio_lens is None:
        raise ValueError("Continuous speaker embedding extraction requires ref_audio_lens")

    feature_extractor, speaker_model = _load_wavlm_base_plus_sv_backend()
    target_sample_rate_hz = int(feature_extractor.sampling_rate)
    audio_examples: list[torch.Tensor] = []
    for waveform, length in zip(ref_audio.detach().cpu(), ref_audio_lens.detach().cpu(), strict=True):
        clipped = waveform[: int(length.item())]
        if sample_rate_hz != target_sample_rate_hz:
            clipped = torchaudio.functional.resample(clipped, sample_rate_hz, target_sample_rate_hz)
        if clipped.numel() < MIN_WAVLM_SPEAKER_EMBEDDING_SAMPLES:
            clipped = F.pad(clipped, (0, MIN_WAVLM_SPEAKER_EMBEDDING_SAMPLES - clipped.numel()))
        audio_examples.append(clipped)

    features = feature_extractor(
        [example.numpy() for example in audio_examples],
        sampling_rate=target_sample_rate_hz,
        return_tensors="pt",
        padding=True,
    )
    speaker_model = speaker_model.to(device)
    with torch.no_grad():
        outputs = speaker_model(
            input_values=features["input_values"].to(device),
            attention_mask=features.get("attention_mask", None).to(device) if features.get("attention_mask") is not None else None,
        )
    embeddings = F.normalize(outputs.embeddings, dim=-1)
    if embeddings.shape[-1] != target_dim:
        raise ValueError(
            f"Speaker embedding backend {backend_name} produced dimension {embeddings.shape[-1]}, "
            f"expected {target_dim}"
        )
    return embeddings


def resolve_speaker_embeddings(
    *,
    speaker_embedding: torch.Tensor | None,
    ref_audio: torch.Tensor | None,
    ref_audio_lens: torch.Tensor | None,
    sample_rate_hz: int,
    backend_name: str,
    target_dim: int,
    device: torch.device,
) -> torch.Tensor:
    if speaker_embedding is not None:
        resolved = speaker_embedding.to(device=device, dtype=torch.float32)
        if resolved.ndim != 2:
            raise ValueError(
                "Cached speaker embeddings must have shape [batch, dim] when provided to the model, "
                f"received {tuple(resolved.shape)}"
            )
        if resolved.shape[-1] != target_dim:
            raise ValueError(
                f"Cached speaker embedding dimension {resolved.shape[-1]} does not match expected {target_dim}"
            )
        return F.normalize(resolved, dim=-1)
    return compute_continuous_speaker_embeddings(
        ref_audio=ref_audio,
        ref_audio_lens=ref_audio_lens,
        sample_rate_hz=sample_rate_hz,
        backend_name=backend_name,
        target_dim=target_dim,
        device=device,
    )
