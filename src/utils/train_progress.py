from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from time import perf_counter


def _format_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "unknown"
    total_seconds = max(int(seconds), 0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _format_metric_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == 0.0:
            return "0.0000"
        magnitude = abs(value)
        if magnitude >= 1000.0:
            return f"{value:.1f}"
        if magnitude >= 10.0:
            return f"{value:.3f}"
        return f"{value:.4f}"
    return str(value)


@dataclass(slots=True)
class TrainProgressReporter:
    task_name: str
    max_steps: int
    start_step: int = 0
    log_every_n_steps: int = 100
    is_primary: bool = True
    _start_time: float = field(default_factory=perf_counter)
    _last_log_time: float = field(init=False)
    _last_log_step: int = field(init=False)
    _loss_window: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    _log_path: Path | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.log_every_n_steps = max(int(self.log_every_n_steps), 1)
        self._last_log_time = self._start_time
        self._last_log_step = int(self.start_step)
        configured_log_path = os.environ.get("TRAIN_PROGRESS_LOG")
        if configured_log_path:
            self._log_path = Path(configured_log_path)
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def _emit(self, line: str) -> None:
        print(line, flush=True)
        if self._log_path is not None:
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{line}\n")

    @property
    def target_step(self) -> int:
        return int(self.start_step) + int(self.max_steps)

    def log_start(self, extra_metrics: Mapping[str, object] | None = None) -> None:
        if not self.is_primary:
            return
        tokens = [
            f"train/start task={self.task_name}",
            f"start_step={self.start_step}",
            f"target_step={self.target_step}",
            f"log_every_n_steps={self.log_every_n_steps}",
        ]
        if extra_metrics:
            tokens.extend(f"{key}={_format_metric_value(value)}" for key, value in extra_metrics.items())
        self._emit(" ".join(tokens))

    def log_step(self, step: int, metrics: Mapping[str, object], force: bool = False) -> None:
        if not self.is_primary:
            return
        if not force:
            relative_step = int(step) - int(self.start_step)
            if int(step) != self.target_step and relative_step > 1 and relative_step % self.log_every_n_steps != 0:
                return

        now = perf_counter()
        elapsed = now - self._start_time
        delta_time = max(now - self._last_log_time, 1.0e-9)
        delta_steps = max(int(step) - self._last_log_step, 1)
        steps_per_sec = float(delta_steps) / delta_time
        remaining_steps = max(self.target_step - int(step), 0)
        eta_seconds = float(remaining_steps) / steps_per_sec if steps_per_sec > 0 else math.inf
        progress = (float(step) / float(self.target_step)) * 100.0 if self.target_step > 0 else 100.0

        raw_loss = metrics.get("loss", metrics.get("total_loss", metrics.get("last_loss")))
        if isinstance(raw_loss, (int, float)):
            self._loss_window.append(float(raw_loss))
        avg_loss = sum(self._loss_window) / len(self._loss_window) if self._loss_window else None

        tokens = [
            f"train/step task={self.task_name}",
            f"step={step}/{self.target_step}",
            f"progress={progress:.2f}%",
        ]
        if isinstance(raw_loss, (int, float)):
            tokens.append(f"loss={float(raw_loss):.4f}")
        if avg_loss is not None:
            tokens.append(f"avg_loss={avg_loss:.4f}")
        tokens.extend(
            [
                f"steps_per_sec={steps_per_sec:.2f}",
                f"elapsed={_format_duration(elapsed)}",
                f"eta={_format_duration(eta_seconds)}",
            ]
        )
        for key, value in metrics.items():
            if key in {"loss", "total_loss", "last_loss"}:
                continue
            tokens.append(f"{key}={_format_metric_value(value)}")
        self._emit(" ".join(tokens))

        self._last_log_time = now
        self._last_log_step = int(step)
