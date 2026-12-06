"""Abstract problem, decision, and partial state definitions for DualBnC."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Decision:
    """A single semantic/master decision proposed at a search stage."""

    stage: int
    decision_id: str
    label: str
    cost: float = 0.0
    metadata: tuple[tuple[str, Any], ...] = field(default_factory=tuple)

    def meta_dict(self) -> dict[str, Any]:
        return dict(self.metadata)


@dataclass(frozen=True)
class PartialState:
    """Immutable partial master decision sequence P_v = (d_1, ..., d_m)."""

    decisions: tuple[Decision, ...] = field(default_factory=tuple)
    prefix_cost: float = 0.0

    @property
    def depth(self) -> int:
        return len(self.decisions)

    @property
    def decision_ids(self) -> frozenset[str]:
        return frozenset(d.decision_id for d in self.decisions)

    @property
    def decision_id_tuple(self) -> tuple[str, ...]:
        return tuple(d.decision_id for d in self.decisions)

    def extend(self, decision: Decision) -> PartialState:
        return PartialState(
            decisions=self.decisions + (decision,),
            prefix_cost=self.prefix_cost + decision.cost,
        )

    def without(self, drop_ids: frozenset[str]) -> PartialState:
        kept = tuple(d for d in self.decisions if d.decision_id not in drop_ids)
        return PartialState(
            decisions=kept,
            prefix_cost=sum(d.cost for d in kept),
        )

    def subset(self, keep_ids: frozenset[str]) -> PartialState:
        kept = tuple(d for d in self.decisions if d.decision_id in keep_ids)
        return PartialState(
            decisions=kept,
            prefix_cost=sum(d.cost for d in kept),
        )


class SemanticCombinatorialProblem(ABC):
    """Abstract hybrid semantic-combinatorial optimization problem."""

    instance_id: str
    num_stages: int

    @abstractmethod
    def describe_problem(self) -> str:
        """Return the natural-language problem description for the LLM."""

    @abstractmethod
    def candidate_decisions(self, state: PartialState) -> list[Decision]:
        """Return structurally available next decisions at the current state."""

    @abstractmethod
    def check_semantic(self, state: PartialState) -> tuple[bool, frozenset[str] | None, str]:
        """Check semantic validity Psi_sem(P_v) = 1.

        Returns:
            (is_valid, minimal_conflict_ids_or_none, reason_message)
        """

    @abstractmethod
    def is_complete(self, state: PartialState) -> bool:
        """Return True iff all master decisions have been assigned."""

    @abstractmethod
    def evaluate_complete(
        self, state: PartialState
    ) -> tuple[bool, float, frozenset[str] | None, str]:
        """Evaluate a complete master decision sequence (including residual y).

        Returns:
            (is_feasible, total_cost, conflict_ids_or_none, reason_message)
        """

    def format_decision(self, decision_id: str) -> str:
        """Human-readable label for a decision ID (used in prompt cut injection)."""
        return decision_id

    def state_signature(self, state: PartialState) -> Hashable | None:
        """Optional residual-equivalence key sigma(P_v) satisfying Assumption (A6).

        Two semantically valid partial states P_1, P_2 with sigma(P_1) == sigma(P_2)
        must have identical valid completion sets E(P_1) == E(P_2) and identical
        optimal completion costs h*(P_1) == h*(P_2).
        """
        return None

    def format_state_prompt(
        self,
        state: PartialState,
        candidates: list[Decision],
        active_cuts: list[str],
        z_inc: float,
    ) -> str:
        """Render the step-level prompt for the LLM proposer."""
        lines = [f"Current stage: {state.depth + 1} / {self.num_stages}"]
        if state.decisions:
            chosen = ", ".join(f"{d.label} (id={d.decision_id}, cost={d.cost:.1f})" for d in state.decisions)
            lines.append(f"Decisions so far (cost={state.prefix_cost:.1f}): {chosen}")
        else:
            lines.append("Decisions so far: None")

        if z_inc < float("inf"):
            lines.append(f"Best complete solution cost found so far (incumbent): {z_inc:.1f}")

        if active_cuts:
            lines.append("PRUNED RULES (do NOT choose combinations violating these):")
            for c in active_cuts:
                lines.append(f"  - {c}")

        lines.append("Available choices for this stage:")
        for c in candidates:
            lines.append(f"  - {c.decision_id}: {c.label} (step_cost={c.cost:.1f})")
        return "\n".join(lines)
