from __future__ import annotations

import math

import pytest

from src.utils.lr_schedule import compute_learning_rate


def test_constant_schedule_returns_base_learning_rate() -> None:
    assert compute_learning_rate(
        schedule_name="constant",
        step_in_run=17,
        total_steps=200,
        base_learning_rate=1.0e-4,
        warmup_steps=0,
        min_learning_rate=1.0e-5,
    ) == pytest.approx(1.0e-4)


def test_linear_warmup_cosine_decay_warms_then_decays_to_minimum() -> None:
    base_lr = 1.0e-4
    min_lr = 1.0e-5

    warmup_value = compute_learning_rate(
        schedule_name="linear_warmup_cosine_decay",
        step_in_run=500,
        total_steps=2000,
        base_learning_rate=base_lr,
        warmup_steps=1000,
        min_learning_rate=min_lr,
    )
    midpoint_value = compute_learning_rate(
        schedule_name="linear_warmup_cosine_decay",
        step_in_run=1500,
        total_steps=2000,
        base_learning_rate=base_lr,
        warmup_steps=1000,
        min_learning_rate=min_lr,
    )
    final_value = compute_learning_rate(
        schedule_name="linear_warmup_cosine_decay",
        step_in_run=2000,
        total_steps=2000,
        base_learning_rate=base_lr,
        warmup_steps=1000,
        min_learning_rate=min_lr,
    )

    assert warmup_value == pytest.approx(base_lr * 0.5)
    expected_midpoint = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * 0.5))
    assert midpoint_value == pytest.approx(expected_midpoint)
    assert final_value == pytest.approx(min_lr)


def test_linear_warmup_cosine_decay_resume_keeps_global_schedule_position() -> None:
    base_lr = 1.0e-4
    min_lr = 1.0e-5
    warmup_steps = 2000
    resumed_steps = 170000
    remaining_steps = 30000

    resumed_first_step = compute_learning_rate(
        schedule_name="linear_warmup_cosine_decay",
        step_in_run=1,
        total_steps=remaining_steps,
        completed_steps_before_run=resumed_steps,
        base_learning_rate=base_lr,
        warmup_steps=warmup_steps,
        min_learning_rate=min_lr,
    )
    uninterrupted_global_step = compute_learning_rate(
        schedule_name="linear_warmup_cosine_decay",
        step_in_run=resumed_steps + 1,
        total_steps=resumed_steps + remaining_steps,
        base_learning_rate=base_lr,
        warmup_steps=warmup_steps,
        min_learning_rate=min_lr,
    )

    assert resumed_first_step == pytest.approx(uninterrupted_global_step)


def test_unsupported_schedule_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported lr_scheduler"):
        compute_learning_rate(
            schedule_name="unknown",
            step_in_run=1,
            total_steps=10,
            base_learning_rate=1.0e-4,
            warmup_steps=0,
            min_learning_rate=1.0e-5,
        )
