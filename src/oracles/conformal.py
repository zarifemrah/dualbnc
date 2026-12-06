"""Split-Conformal Hybrid Dual Oracle implementing Theorem 1b.

Combines an exact admissible quantitative oracle h_exact(P_v) with a heuristic/neural
semantic residual estimator h_sem_hat(P_v) calibrated via instance-level max-overestimation
nonconformity scores S_i = max_{d} (h_sem_hat(x*_{i,<=d}) - h_sem*(x*_{i,<=d})),
guaranteeing simultaneous prefix admissibility with probability >= 1 - alpha.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from src.core.problem import PartialState
from src.oracles.base import BoundResult, DualOracle


def calibrate_conformal_quantile(
    calibration_max_overestimations: list[float],
    alpha: float = 0.05,
) -> float:
    """Compute the finite-sample split-conformal quantile q_{1-alpha} (Theorem 1b).

    Args:
        calibration_max_overestimations: Instance-level scores S_1, ..., S_n where
            S_i = max_{0 <= d <= |x*_i|} (h_sem_hat(x*_{i,<=d}) - h_sem*(x*_{i,<=d})).
        alpha: Miscoverage rate in (0, 1).

    Returns:
        q_hat such that P(S_test <= q_hat) >= 1 - alpha under exchangeability.
    """
    n = len(calibration_max_overestimations)
    if n == 0:
        raise ValueError("Need at least 1 calibration score.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    sorted_scores = sorted(calibration_max_overestimations)
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return float("inf")
    return sorted_scores[rank - 1]


class ConformalHybridOracle(DualOracle):
    """Wraps an exact DualOracle + heuristic semantic cost estimator with conformal calibration."""

    def __init__(
        self,
        exact_oracle: DualOracle,
        semantic_estimator: Callable[[PartialState], float],
        q_hat: float,
    ) -> None:
        self.exact_oracle = exact_oracle
        self.semantic_estimator = semantic_estimator
        self.q_hat = q_hat

    def bound(self, state: PartialState) -> BoundResult:
        base = self.exact_oracle.bound(state)
        if not base.feasible:
            return base

        # Add calibrated conformal lower bound on remaining semantic cost (floored at 0 if non-negative)
        sem_hat = self.semantic_estimator(state)
        conformal_sem_lb = max(0.0, sem_hat - self.q_hat) if self.q_hat < float("inf") else 0.0

        return BoundResult(
            feasible=True,
            lower_bound=base.lower_bound + conformal_sem_lb,
            reduced_costs=base.reduced_costs,
            dual_info=base.dual_info,
            solve_time_ms=base.solve_time_ms,
            reason=base.reason,
        )
