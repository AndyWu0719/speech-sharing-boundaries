import torch
import torch.nn.functional as F
from torch.autograd import Function


class _GradientReversal(Function):
    @staticmethod
    def forward(ctx: Function, inputs: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return inputs.clone()

    @staticmethod
    def backward(ctx: Function, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.scale * grad_output, None


def gradient_reversal(inputs: torch.Tensor, scale: float) -> torch.Tensor:
    return _GradientReversal.apply(inputs, scale)


def compute_energy_targets(audio: torch.Tensor, audio_lens: torch.Tensor) -> torch.Tensor:
    max_samples = audio.shape[1]
    mask = torch.arange(max_samples, device=audio.device).unsqueeze(0) < audio_lens.unsqueeze(1)
    masked_audio = audio.abs() * mask
    return masked_audio.sum(dim=1) / audio_lens.clamp_min(1)


def compute_pitch_targets(audio: torch.Tensor, audio_lens: torch.Tensor, sample_rate_hz: int) -> torch.Tensor:
    if audio.shape[1] < 2:
        return torch.zeros(audio.shape[0], device=audio.device)
    valid_pairs = torch.arange(audio.shape[1] - 1, device=audio.device).unsqueeze(0) < (audio_lens - 1).clamp_min(0).unsqueeze(1)
    zero_crossings = ((audio[:, 1:] * audio[:, :-1]) < 0).float() * valid_pairs
    duration_seconds = audio_lens.float().clamp_min(1.0) / float(sample_rate_hz)
    return zero_crossings.sum(dim=1) / duration_seconds.clamp_min(1.0e-6) / 2.0


def compute_factorization_losses(
    *,
    zc_speaker_logits: torch.Tensor | None,
    za_speaker_logits: torch.Tensor | None,
    f0_prediction: torch.Tensor | None,
    energy_prediction: torch.Tensor | None,
    speaker_id: torch.Tensor,
    audio: torch.Tensor,
    audio_lens: torch.Tensor,
    sample_rate_hz: int,
    zc_speaker_adv_loss_weight: float,
    za_speaker_cls_loss_weight: float,
    f0_loss_weight: float,
    energy_loss_weight: float,
) -> dict[str, torch.Tensor]:
    losses: dict[str, torch.Tensor] = {}
    if zc_speaker_logits is not None:
        losses["speaker_adv"] = F.cross_entropy(zc_speaker_logits, speaker_id) * zc_speaker_adv_loss_weight
    if za_speaker_logits is not None:
        losses["speaker_cls"] = F.cross_entropy(za_speaker_logits, speaker_id) * za_speaker_cls_loss_weight
    if f0_prediction is not None:
        f0_target = compute_pitch_targets(audio, audio_lens, sample_rate_hz)
        losses["f0_aux"] = F.mse_loss(f0_prediction, f0_target) * f0_loss_weight
    if energy_prediction is not None:
        energy_target = compute_energy_targets(audio, audio_lens)
        losses["energy_aux"] = F.mse_loss(energy_prediction, energy_target) * energy_loss_weight
    return losses
