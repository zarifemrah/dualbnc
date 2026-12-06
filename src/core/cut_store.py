"""Cross-branch Type I (Feasibility) and Type II (Optimality / LBBD) CutStore."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from .problem import Decision


@dataclass
class FeasibilityCut:
    """Type I cut: no valid solution may contain all decisions in `core`."""

    core: frozenset[str]
    reason: str
    source: str = "iis"
    hits: int = 0


@dataclass
class OptimalityCut:
    """Type IIa bound-core cut: any completion containing `core` has cost >= `bound_value`."""

    core: frozenset[str]
    bound_value: float
    reason: str
    hits: int = 0


@dataclass
class LinearBendersCut:
    """Type IIb dual linear Benders cut: z(P') >= g(P') + const_term + sum_{d in P'} coeffs[d]."""

    const_term: float
    coeffs: dict[str, float]
    reason: str
    hits: int = 0

    def evaluate(self, decision_ids: frozenset[str], prefix_cost: float) -> float:
        return prefix_cost + self.const_term + sum(self.coeffs.get(d, 0.0) for d in decision_ids)


class CutStore:
    """Persistent cross-branch database of Type I & Type II cuts with O(deg) lookup."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.feas_cuts: list[FeasibilityCut] = []
        self.opt_cuts: list[OptimalityCut] = []
        self.benders_cuts: list[LinearBendersCut] = []

        # Inverted indices: decision_id -> list of indices in feas_cuts / opt_cuts
        self._feas_by_dec: dict[str, list[int]] = defaultdict(list)
        self._opt_by_dec: dict[str, list[int]] = defaultdict(list)
        self._feas_cores: set[frozenset[str]] = set()
        self._opt_cores: dict[frozenset[str], int] = {}

        # State-dominance / transposition table: signature -> best seen prefix cost
        self._best_prefix_by_sig: dict[Hashable, float] = {}
        self._infeas_sigs: set[Hashable] = set()
        self.dominance_hits: int = 0

    def mark_signature_infeasible(self, sig: Hashable | None) -> None:
        """Record that all partial states with residual signature `sig` are infeasible."""
        if sig is not None:
            self._infeas_sigs.add(sig)

    def check_strict_dominance(self, sig: Hashable | None, prefix_cost: float) -> bool:
        """Check if a popped node is strictly dominated by a newer cheaper/infeasible sibling."""
        if sig is None:
            return False
        if sig in self._infeas_sigs:
            self.dominance_hits += 1
            return True
        best = self._best_prefix_by_sig.get(sig)
        if best is not None and best < prefix_cost:
            self.dominance_hits += 1
            return True
        return False

    def check_and_register_dominance(self, sig: Hashable | None, prefix_cost: float) -> bool:
        """Check if a newly generated semantically valid state is dominated; otherwise register it.

        Uses exact comparison (<=) at generation time so equal-cost ties are broken strictly
        by creation order (well-founded, acyclic) and strictly cheaper paths are never pruned.
        """
        if sig is None:
            return False
        if sig in self._infeas_sigs:
            self.dominance_hits += 1
            return True
        best = self._best_prefix_by_sig.get(sig)
        if best is not None and best <= prefix_cost:
            self.dominance_hits += 1
            return True
        self._best_prefix_by_sig[sig] = prefix_cost
        return False

    @property
    def num_feas_cuts(self) -> int:
        return len(self.feas_cuts)

    @property
    def num_opt_cuts(self) -> int:
        return len(self.opt_cuts)

    @property
    def num_benders_cuts(self) -> int:
        return len(self.benders_cuts)

    def add_feasibility_cut(
        self, core: frozenset[str], reason: str = "", source: str = "iis"
    ) -> bool:
        """Add a Type I feasibility nogood cut if not already subsumed. Returns True if added."""
        if not core or core in self._feas_cores:
            return False
        # Subsumption check: if any existing cut is a subset of `core`, `core` is redundant
        for existing in self.feas_cuts:
            if existing.core.issubset(core):
                return False

        idx = len(self.feas_cuts)
        self.feas_cuts.append(FeasibilityCut(core=core, reason=reason, source=source))
        self._feas_cores.add(core)
        for d in core:
            self._feas_by_dec[d].append(idx)
        return True

    def add_optimality_cut(
        self, core: frozenset[str], bound_value: float, reason: str = ""
    ) -> bool:
        """Add a Type IIa bound-core optimality cut if not subsumed. Returns True if added."""
        if not core:
            return False
        if core in self._opt_cores:
            existing = self.opt_cuts[self._opt_cores[core]]
            if bound_value > existing.bound_value + self.eps:
                existing.bound_value = bound_value
                existing.reason = reason
                return True
            return False

        # Subsumption check: existing subset cut with >= bound_value dominates this cut
        for existing in self.opt_cuts:
            if existing.core.issubset(core) and existing.bound_value >= bound_value - self.eps:
                return False

        idx = len(self.opt_cuts)
        self.opt_cuts.append(OptimalityCut(core=core, bound_value=bound_value, reason=reason))
        self._opt_cores[core] = idx
        for d in core:
            self._opt_by_dec[d].append(idx)
        return True

    def add_benders_cut(self, cut: LinearBendersCut) -> bool:
        """Add a Type IIb dual linear Benders cut."""
        self.benders_cuts.append(cut)
        return True

    def check_state(
        self,
        decision_ids: frozenset[str],
        prefix_cost: float,
        z_inc: float,
    ) -> tuple[bool, str | None, frozenset[str] | None]:
        """Check whether `decision_ids` violates any active Type I or Type II cut.

        Returns:
            (is_cut, cut_type, violating_core_or_none)
            cut_type is one of: "feas_cut", "opt_cut", "benders_cut", or None.
        """
        # 1. Check Type I Feasibility cuts
        checked_feas: set[int] = set()
        for d in decision_ids:
            for idx in self._feas_by_dec.get(d, ()):
                if idx in checked_feas:
                    continue
                checked_feas.add(idx)
                cut = self.feas_cuts[idx]
                if cut.core.issubset(decision_ids):
                    cut.hits += 1
                    return True, "feas_cut", cut.core

        # 2. Check Type IIa Optimality bound-core cuts (only active when z_inc < inf)
        if z_inc < float("inf"):
            checked_opt: set[int] = set()
            for d in decision_ids:
                for idx in self._opt_by_dec.get(d, ()):
                    if idx in checked_opt:
                        continue
                    checked_opt.add(idx)
                    cut = self.opt_cuts[idx]
                    if cut.bound_value >= z_inc - self.eps and cut.core.issubset(decision_ids):
                        cut.hits += 1
                        return True, "opt_cut", cut.core

            # 3. Check Type IIb Linear Benders cuts
            for bcut in self.benders_cuts:
                if bcut.evaluate(decision_ids, prefix_cost) >= z_inc - self.eps:
                    bcut.hits += 1
                    return True, "benders_cut", None

        return False, None, None

    def is_candidate_cut(
        self,
        current_ids: frozenset[str],
        candidate: Decision,
        current_prefix_cost: float,
        z_inc: float,
    ) -> tuple[bool, str | None]:
        """O(deg(candidate)) pre-LLM check: would extending `current_ids` by `candidate` hit a cut?"""
        cand_id = candidate.decision_id
        extended_ids = current_ids | {cand_id}

        # Only need to check cuts that contain `cand_id` (since `current_ids` was already checked)
        for idx in self._feas_by_dec.get(cand_id, ()):
            cut = self.feas_cuts[idx]
            if cut.core.issubset(extended_ids):
                cut.hits += 1
                return True, "feas_cut"

        if z_inc < float("inf"):
            for idx in self._opt_by_dec.get(cand_id, ()):
                cut = self.opt_cuts[idx]
                if cut.bound_value >= z_inc - self.eps and cut.core.issubset(extended_ids):
                    cut.hits += 1
                    return True, "opt_cut"

            ext_cost = current_prefix_cost + candidate.cost
            for bcut in self.benders_cuts:
                if bcut.evaluate(extended_ids, ext_cost) >= z_inc - self.eps:
                    bcut.hits += 1
                    return True, "benders_cut"

        return False, None

    def get_relevant_cuts_for_prompt(
        self,
        current_ids: frozenset[str],
        z_inc: float,
        max_cuts: int = 5,
        formatter: Callable[[str], str] | None = None,
    ) -> list[str]:
        """Return up to `max_cuts` concise natural-language rules for cuts 1 step away from firing."""
        fmt = formatter if formatter is not None else (lambda x: x)
        rendered: list[tuple[int, str]] = []

        for cut in self.feas_cuts:
            rem = cut.core - current_ids
            if len(rem) == 1:
                blocked = next(iter(rem))
                others = ", ".join(fmt(d) for d in sorted(cut.core - rem))
                msg = (
                    f"Do NOT choose {fmt(blocked)}"
                    + (f" (incompatible with {others}: infeasible)" if others else " (infeasible)")
                )
                rendered.append((cut.hits + 10, msg))

        if z_inc < float("inf"):
            for cut in self.opt_cuts:
                if cut.bound_value < z_inc - self.eps:
                    continue
                rem = cut.core - current_ids
                if len(rem) == 1:
                    blocked = next(iter(rem))
                    others = ", ".join(fmt(d) for d in sorted(cut.core - rem))
                    msg = (
                        f"Do NOT choose {fmt(blocked)}"
                        + (f" with {others}" if others else "")
                        + f" (provably costs >= {cut.bound_value:.1f}, worse than incumbent {z_inc:.1f})"
                    )
                    rendered.append((cut.hits + 5, msg))

        rendered.sort(key=lambda x: -x[0])
        return [msg for _, msg in rendered[:max_cuts]]
