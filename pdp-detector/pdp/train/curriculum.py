"""Degradation curriculum (plan phase 5).

Roughly the first `warmup_epochs` run near-clean, then severity ramps to full.
The reason is specifically about the offset head: at full severity from step
zero the heatmap is still guessing, so the offset loss is being computed on
cells that are wrong, and it receives incoherent gradients for long enough
that it settles into predicting the cell centre for everything.  Once it does
that it never recovers, because a converged heatmap alone gives no signal
about where inside the cell the answer lies.

The heatmap tolerates a hard start; the offset head does not, and it is the
half that determines whether the model beats the classical detector on
precision or merely on recall.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Curriculum:
    total_epochs: int = 150
    warmup_epochs: int = 20
    warmup_severity: float = 0.15
    max_severity: float = 1.0
    ramp_epochs: int | None = None    # default: ramp over the remaining epochs

    def severity(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            return self.warmup_severity
        ramp = self.ramp_epochs
        if ramp is None:
            ramp = max(1, self.total_epochs - self.warmup_epochs)
        t = min(1.0, (epoch - self.warmup_epochs) / float(ramp))
        return self.warmup_severity + t * (self.max_severity - self.warmup_severity)

    def schedule(self) -> list[float]:
        return [self.severity(e) for e in range(self.total_epochs)]
