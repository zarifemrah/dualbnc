"""Abstract interface for admissible dual bounding oracles and cut extractors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.core.cut_store import LinearBendersCut
from src.core.problem import PartialState


@dataclass
class BoundResult:
    """Output of a single dual relaxation / bounding oracle call."""

    feasible: bool
    lower_bound: float
    reduced_costs: dict[str, float] = field(default_factory=dict)
    dual_info: dict[str, Any] = field(default_factory=dict)
    conflict_core: frozenset[str] | None = None
    solve_time_ms: float = 0.0
    reason: str = ""


class DualOracle(ABC):
    """Admissible lower-bounding oracle and Type I / Type II cut extractor."""

    cut_lp_calls: int = 0
    core_method: str = "linear"  # "linear" or "quickxplain"
    max_core_calls: int | None = None

    @abstractmethod
    def bound(self, state: PartialState) -> BoundResult:
        """Compute admissible lower bound z_lb(v) = g(P_v) + h_lb(P_v).

        If the relaxation is infeasible, returns BoundResult(feasible=False, lower_bound=inf).
        """

    def _quickxplain_subset(
        self,
        state: PartialState,
        items: list,
        predicate,
        max_calls: int | None = None,
    ) -> tuple[list, float]:
        """Junker (2004) divide-and-conquer QuickXplain over commutative decision subsets.

        Returns (minimal_subset, certified_bound) satisfying `predicate(res)`.
        If `max_calls` is reached, safely returns a sound superset satisfying `predicate`.
        """
        calls_used = 0
        last_good_bound = float("inf")

        def holds(bg: list) -> bool:
            nonlocal calls_used, last_good_bound
            if max_calls is not None and calls_used >= max_calls:
                return False
            ids = frozenset(x.decision_id for x in bg)
            self.cut_lp_calls = getattr(self, "cut_lp_calls", 0) + 1
            calls_used += 1
            res = self.bound(state.subset(ids))
            ok, bval = predicate(res)
            if ok:
                last_good_bound = bval
            return ok

        def qx(bg: list, delta: list, cands: list) -> list:
            if delta and holds(bg):
                return []
            if len(cands) <= 1:
                return list(cands)
            if max_calls is not None and calls_used >= max_calls:
                return list(cands)
            mid = len(cands) // 2
            c1, c2 = cands[:mid], cands[mid:]
            d2 = qx(bg + c1, c1, c2)
            d1 = qx(bg + d2, d2, c1)
            return d1 + d2

        if not items:
            return [], float("inf")
        core_items = qx([], [], items)
        # Re-verify bound on final core if needed for exact tau
        if core_items:
            ids = frozenset(x.decision_id for x in core_items)
            self.cut_lp_calls = getattr(self, "cut_lp_calls", 0) + 1
            res = self.bound(state.subset(ids))
            ok, bval = predicate(res)
            if ok:
                return core_items, bval
        return list(items), last_good_bound

    def extract_feasibility_core(
        self, state: PartialState, bound_result: BoundResult
    ) -> frozenset[str] | None:
        """Extract a minimal infeasible subset C_feas <= P_v (Type I cut) on set-factored domains."""
        if bound_result.conflict_core is not None:
            return bound_result.conflict_core
        if not state.decisions:
            return None

        if getattr(self, "core_method", "linear") == "quickxplain":
            core_items, _ = self._quickxplain_subset(
                state,
                list(state.decisions),
                predicate=lambda r: (not r.feasible, float("inf")),
                max_calls=getattr(self, "max_core_calls", None),
            )
            core = frozenset(x.decision_id for x in core_items)
            return core if core else None

        # Linear deletion minimization: try dropping each decision; keep only if needed for infeas
        active = list(state.decisions)
        calls = 0
        cap = getattr(self, "max_core_calls", None)
        for d in list(state.decisions):
            if cap is not None and calls >= cap:
                break
            trial_ids = frozenset(x.decision_id for x in active if x.decision_id != d.decision_id)
            trial_state = state.subset(trial_ids)
            self.cut_lp_calls = getattr(self, "cut_lp_calls", 0) + 1
            calls += 1
            res = self.bound(trial_state)
            if not res.feasible:
                active = [x for x in active if x.decision_id != d.decision_id]

        core = frozenset(x.decision_id for x in active)
        return core if core else None

    def extract_optimality_core(
        self,
        state: PartialState,
        z_inc: float,
        bound_result: BoundResult,
        eps: float = 1e-6,
    ) -> tuple[frozenset[str], float] | None:
        """Extract a minimal subset C_opt <= P_v such that z_rel(C_opt) >= z_inc - eps (Type IIa)."""
        if not state.decisions or bound_result.lower_bound < z_inc - eps:
            return None

        order = sorted(state.decisions, key=lambda d: d.cost)

        if getattr(self, "core_method", "linear") == "quickxplain":
            # Place higher-cost decisions earlier in cands so QuickXplain keeps high-impact decisions
            desc_order = list(reversed(order))
            core_items, tau = self._quickxplain_subset(
                state,
                desc_order,
                predicate=lambda r: (
                    (not r.feasible) or (r.lower_bound >= z_inc - eps),
                    float("inf") if not r.feasible else r.lower_bound,
                ),
                max_calls=getattr(self, "max_core_calls", None),
            )
            core = frozenset(x.decision_id for x in core_items)
            if not core:
                return None
            return core, tau

        # Linear deletion: sort ascending by step cost so low-impact decisions are tested for removal first
        active = list(state.decisions)
        active_bound = bound_result.lower_bound
        calls = 0
        cap = getattr(self, "max_core_calls", None)

        for d in order:
            if len(active) <= 1 or (cap is not None and calls >= cap):
                break
            trial_ids = frozenset(x.decision_id for x in active if x.decision_id != d.decision_id)
            trial_state = state.subset(trial_ids)
            self.cut_lp_calls = getattr(self, "cut_lp_calls", 0) + 1
            calls += 1
            res = self.bound(trial_state)
            if (not res.feasible) or (res.lower_bound >= z_inc - eps):
                active = [x for x in active if x.decision_id != d.decision_id]
                active_bound = float("inf") if not res.feasible else res.lower_bound

        core = frozenset(x.decision_id for x in active)
        if not core:
            return None
        return core, active_bound

    def extract_linear_benders_cut(
        self, state: PartialState, bound_result: BoundResult
    ) -> LinearBendersCut | None:
        """Optional Type IIb dual linear Benders cut Phi(P'; lambda*) >= z_inc."""
        return None
