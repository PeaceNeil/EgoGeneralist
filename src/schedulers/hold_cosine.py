"""Optimizer LR schedule: initial plateau followed by a single cosine decay."""

import math

from torch.optim.lr_scheduler import LRScheduler


class HoldCosineAnnealingLR(LRScheduler):
    """Use the existing pre-Accelerate T_max units, including the hold phase.

    The plateau preserves each parameter group's initial LR. At and beyond
    T_max the LR stays at eta_min rather than starting another cosine cycle.
    """

    def __init__(
        self, optimizer, T_max, hold_fraction=0.1, eta_min=0.0, last_epoch=-1
    ):
        if not math.isfinite(T_max) or T_max <= 0:
            raise ValueError("T_max must be positive and finite")
        if not 0 <= hold_fraction < 1:
            raise ValueError("hold_fraction must be in [0, 1)")
        if not math.isfinite(eta_min) or eta_min < 0:
            raise ValueError("eta_min must be nonnegative and finite")
        self.T_max = T_max
        self.hold_fraction = hold_fraction
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        hold_steps = self.hold_fraction * self.T_max
        progress = min(
            1.0, max(0.0, (self.last_epoch - hold_steps) / (self.T_max - hold_steps))
        )
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.eta_min + (base_lr - self.eta_min) * factor
            for base_lr in self.base_lrs
        ]
