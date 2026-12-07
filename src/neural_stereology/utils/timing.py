"""Wall-clock timing of pipeline stages, to see where a run spends its time."""

from __future__ import annotations

import time
from contextlib import contextmanager


class StageTimer:
    """Accumulates the duration of named stages.

    A stage entered several times (e.g. once per sample) is summed, so the summary
    shows the total cost of each kind of work::

        timer = StageTimer()
        with timer.stage("sections"):
            ...
        print(timer.summary())
    """

    def __init__(self) -> None:
        self.durations: dict[str, float] = {}
        self._start = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.durations[name] = self.durations.get(name, 0.0) + time.perf_counter() - start

    @property
    def total(self) -> float:
        """Seconds since the timer was created."""
        return time.perf_counter() - self._start

    def as_dict(self) -> dict[str, float]:
        return {**{name: round(value, 3) for name, value in self.durations.items()}, "total": round(self.total, 3)}

    def summary(self) -> str:
        total = self.total
        width = max((len(name) for name in self.durations), default=5)
        lines = [
            f"{name:<{width}}  {value:9.2f} s  {100 * value / total:5.1f} %"
            for name, value in self.durations.items()
        ]
        lines.append(f"{'total':<{width}}  {total:9.2f} s")
        return "\n".join(lines)
