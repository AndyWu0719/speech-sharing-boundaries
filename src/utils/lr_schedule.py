from __future__ import annotations

import math


def compute_learning_rate(
    *,
    schedule_name: str,
    step_in_run: int,
    total_steps: int,
    completed_steps_before_run: int = 0,
    base_learning_rate: float,
    warmup_steps: int = 0,
    min_learning_rate: float | None = None,
) -> float:
    if min_learning_rate is None:
        min_learning_rate = base_learning_rate
    if schedule_name == "constant":
        return float(base_learning_rate)
    if schedule_name != "linear_warmup_cosine_decay":
        raise ValueError(f"Unsupported lr_scheduler: {schedule_name}")

    bounded_step = max(int(completed_steps_before_run) + int(step_in_run), 0)
    bounded_warmup = max(int(warmup_steps), 0)
    bounded_total_steps = max(int(completed_steps_before_run) + int(total_steps), 1)
    if bounded_warmup > 0 and bounded_step <= bounded_warmup:
        return float(base_learning_rate) * float(bounded_step) / float(bounded_warmup)

    decay_steps = max(bounded_total_steps - bounded_warmup, 1)
    decay_progress = min(max(bounded_step - bounded_warmup, 0) / decay_steps, 1.0)
    cosine_scale = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
    return float(min_learning_rate) + (float(base_learning_rate) - float(min_learning_rate)) * cosine_scale
