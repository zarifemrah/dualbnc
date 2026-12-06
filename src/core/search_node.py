"""Search tree node representation for DualBnC."""

from __future__ import annotations

from dataclasses import dataclass, field

from .problem import PartialState


@dataclass
class SearchNode:
    """A node v = (P_v, M_v, z_lb) in the DualBnC search tree."""

    node_id: int
    parent_id: int | None
    state: PartialState
    lower_bound: float
    log_prob: float = 0.0
    fixed_out: frozenset[str] = field(default_factory=frozenset)

    @property
    def depth(self) -> int:
        return self.state.depth

    def priority_key(self) -> tuple[float, float, int]:
        """Best-bound priority key: lowest lower_bound first, tie-break by higher log_prob."""
        return (self.lower_bound, -self.log_prob, self.node_id)
