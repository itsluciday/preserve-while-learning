"""Degradation-aware task switching over a three-epoch loss mean."""

import math
from collections import deque


class DegradationSwitch:
    threshold = 0.02
    window_size = 3

    def __init__(self):
        self.history = {task: deque(maxlen=self.window_size) for task in ("det", "seg")}
        self.best = dict(det=None, seg=None)

    def update(self, active_task, losses):
        if active_task not in self.history:
            raise ValueError(f"Unknown task: {active_task}")
        values = {task: float(losses[task]) for task in self.history}
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("Validation losses must be finite and nonnegative")
        averages = {}
        for task, value in values.items():
            self.history[task].append(value)
            average = (
                sum(self.history[task]) / self.window_size
                if len(self.history[task]) == self.window_size
                else None
            )
            averages[task] = average
            if average is not None:
                self.best[task] = (
                    average if self.best[task] is None else min(self.best[task], average)
                )
        inactive = "seg" if active_task == "det" else "det"
        average = averages[inactive]
        limit = None if self.best[inactive] is None else self.best[inactive] * (1 + self.threshold)
        switch = average is not None and average > limit
        return switch, dict(
            active_task=active_task,
            inactive_task=inactive,
            losses=values,
            moving_average=averages,
            historical_min=dict(self.best),
            limit=limit,
            switch_next=switch,
        )

    def state_dict(self):
        return dict(history={k: list(v) for k, v in self.history.items()}, best=dict(self.best))

    def load_state_dict(self, state):
        self.history = {
            k: deque(state["history"][k], maxlen=self.window_size) for k in ("det", "seg")
        }
        self.best = dict(state["best"])
