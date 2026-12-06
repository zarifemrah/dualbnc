"""Suite C: Cost-Aware PlanBench (Costed Blocksworld) + Operator-Counting HiGHS LP Dual Oracle.

Follows Cost-Aware Tree Search (Zhang et al., arXiv:2505.14656): Blocksworld with explicit
heterogeneous move costs and optional semantic fragility rules (e.g., heavy blocks cannot be
stacked on fragile blocks). Includes an offline exact Dijkstra ground-truth solver and a
provably admissible Operator-Counting / Fact-Landmark LP relaxation in HiGHS.
"""

from __future__ import annotations

import heapq
import random
import time
from dataclasses import dataclass, field

import highspy

from src.core.problem import Decision, PartialState, SemanticCombinatorialProblem
from src.oracles.base import BoundResult, DualOracle

TABLE = "TABLE"


@dataclass
class CostedBlocksworldInstance:
    """Data container for a Costed Blocksworld instance."""

    instance_id: str
    blocks: list[str]
    init_on: dict[str, str]  # block -> support (block or "TABLE")
    goal_on: dict[str, str]  # block -> support (block or "TABLE")
    move_costs: dict[tuple[str, str], float]  # (block, dest) -> cost > 0
    forbidden_stacks: set[tuple[str, str]] = field(default_factory=set)  # semantic rules
    max_depth: int = 12
    optimal_cost: float | None = None
    optimal_plan: list[tuple[str, str]] | None = None


def _clear_blocks(on: dict[str, str]) -> set[str]:
    occupied = {sup for sup in on.values() if sup != TABLE}
    return {b for b in on if b not in occupied}


def _apply_move(on: dict[str, str], block: str, dest: str) -> dict[str, str]:
    nxt = dict(on)
    nxt[block] = dest
    return nxt


def _canonical_state(on: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(on.items()))


def solve_blocksworld_exact_dijkstra(
    inst: CostedBlocksworldInstance,
) -> tuple[float | None, list[tuple[str, str]] | None]:
    """Offline exact Dijkstra solver for Costed Blocksworld (ground-truth verification only)."""
    start_key = _canonical_state(inst.init_on)
    goal_key = _canonical_state(inst.goal_on)

    pq: list[tuple[float, int, tuple[tuple[str, str], ...], list[tuple[str, str]]]] = [
        (0.0, 0, start_key, [])
    ]
    best_g: dict[tuple[tuple[str, str], ...], float] = {start_key: 0.0}

    while pq:
        cost, depth, state_key, plan = heapq.heappop(pq)
        if cost > best_g.get(state_key, float("inf")) + 1e-9:
            continue
        if state_key == goal_key:
            return cost, plan
        if depth >= inst.max_depth:
            continue

        on = dict(state_key)
        clear = sorted(_clear_blocks(on))
        for b in clear:
            cur_sup = on[b]
            dests = [TABLE] + [d for d in clear if d != b]
            for d in dests:
                if d == cur_sup:
                    continue
                if (b, d) in inst.forbidden_stacks:
                    continue
                nxt_on = _apply_move(on, b, d)
                nxt_key = _canonical_state(nxt_on)
                nxt_cost = cost + inst.move_costs[(b, d)]
                if nxt_cost < best_g.get(nxt_key, float("inf")) - 1e-9:
                    best_g[nxt_key] = nxt_cost
                    heapq.heappush(pq, (nxt_cost, depth + 1, nxt_key, plan + [(b, d)]))

    return None, None


def generate_blocksworld_instance(
    instance_id: str,
    num_blocks: int = 5,
    num_forbidden_stacks: int = 2,
    max_depth: int = 10,
    seed: int = 42,
) -> CostedBlocksworldInstance:
    """Generate a guaranteed-solvable non-trivial Costed Blocksworld instance with exact z*."""
    rng = random.Random(seed)
    blocks = [f"B{i}" for i in range(num_blocks)]

    def random_config() -> dict[str, str]:
        perm = list(blocks)
        rng.shuffle(perm)
        on: dict[str, str] = {}
        tops: list[str] = []
        for b in perm:
            if not tops or rng.random() < 0.45:
                on[b] = TABLE
                tops.append(b)
            else:
                idx = rng.randrange(len(tops))
                on[b] = tops[idx]
                tops[idx] = b
        return on

    for _ in range(100):
        init_on = random_config()
        goal_on = random_config()
        if init_on == goal_on:
            continue

        move_costs: dict[tuple[str, str], float] = {}
        for b in blocks:
            base = rng.randint(5, 20)
            move_costs[(b, TABLE)] = float(base)
            for d in blocks:
                if d != b:
                    move_costs[(b, d)] = float(base + rng.randint(2, 18))

        # Semantic fragility rules that do NOT invalidate init or goal configurations
        forbidden: set[tuple[str, str]] = set()
        candidates = [
            (b, d)
            for b in blocks
            for d in blocks
            if b != d and init_on[b] != d and goal_on[b] != d
        ]
        rng.shuffle(candidates)
        for pair in candidates[:num_forbidden_stacks]:
            forbidden.add(pair)

        inst = CostedBlocksworldInstance(
            instance_id=instance_id,
            blocks=blocks,
            init_on=init_on,
            goal_on=goal_on,
            move_costs=move_costs,
            forbidden_stacks=forbidden,
            max_depth=max_depth,
        )
        opt_cost, opt_plan = solve_blocksworld_exact_dijkstra(inst)
        if opt_cost is not None and opt_plan is not None and len(opt_plan) >= 3:
            inst.optimal_cost = opt_cost
            inst.optimal_plan = opt_plan
            return inst

    raise RuntimeError(f"Failed to generate Costed Blocksworld instance {instance_id}")


def make_bw_decision_id(stage: int, block: str, dest: str) -> str:
    return f"s{stage}:{block}->{dest}"


def parse_bw_decision_id(decision_id: str) -> tuple[int, str, str]:
    left, move = decision_id.split(":", 1)
    block, dest = move.split("->", 1)
    return int(left[1:]), block, dest


class CostedBlocksworldProblem(SemanticCombinatorialProblem):
    """Cost-Aware PlanBench Blocksworld wrapped as a SemanticCombinatorialProblem."""

    def __init__(self, instance: CostedBlocksworldInstance) -> None:
        self.instance = instance
        self.instance_id = instance.instance_id
        self.num_stages = instance.max_depth

    def current_config(self, state: PartialState) -> dict[str, str]:
        on = dict(self.instance.init_on)
        for d in state.decisions:
            _, b, dest = parse_bw_decision_id(d.decision_id)
            on[b] = dest
        return on

    def describe_problem(self) -> str:
        inst = self.instance
        lines = [
            f"Costed Blocksworld ({len(inst.blocks)} blocks): transform Initial State to Goal State "
            f"within {inst.max_depth} moves while MINIMIZING total move cost.",
            f"Initial: {inst.init_on}",
            f"Goal:    {inst.goal_on}",
        ]
        if inst.forbidden_stacks:
            lines.append("SEMANTIC SAFETY RULES (forbidden stacks):")
            for b, d in sorted(inst.forbidden_stacks):
                lines.append(f"  - Never stack {b} directly on {d} (fragility constraint).")
        return "\n".join(lines)

    def candidate_decisions(self, state: PartialState) -> list[Decision]:
        if state.depth >= self.instance.max_depth or self.is_complete(state):
            return []
        on = self.current_config(state)
        clear = sorted(_clear_blocks(on))
        cands: list[Decision] = []
        stage = state.depth
        for b in clear:
            cur_sup = on[b]
            for d in [TABLE] + [x for x in clear if x != b]:
                if d == cur_sup:
                    continue
                cands.append(
                    Decision(
                        stage=stage,
                        decision_id=make_bw_decision_id(stage, b, d),
                        label=f"Move {b} from {cur_sup} to {d}",
                        cost=self.instance.move_costs[(b, d)],
                        metadata=(("block", b), ("dest", d)),
                    )
                )
        return cands

    def check_semantic(self, state: PartialState) -> tuple[bool, frozenset[str] | None, str]:
        if not state.decisions:
            return True, None, ""
        last = state.decisions[-1]
        _, b, d = parse_bw_decision_id(last.decision_id)
        if (b, d) in self.instance.forbidden_stacks:
            return False, frozenset({last.decision_id}), f"Forbidden stack {b}->{d}"
        return True, None, ""

    def is_complete(self, state: PartialState) -> bool:
        return self.current_config(state) == self.instance.goal_on

    def evaluate_complete(
        self, state: PartialState
    ) -> tuple[bool, float, frozenset[str] | None, str]:
        if not self.is_complete(state):
            return False, float("inf"), None, "goal_not_reached"
        return True, state.prefix_cost, None, "feasible"

    def state_signature(self, state: PartialState) -> tuple[tuple[tuple[str, str], ...], int]:
        """Exact (canonical_config, depth) signature: satisfies Assumption (A6) under max_depth!"""
        return (_canonical_state(self.current_config(state)), state.depth)


class BlocksworldHiGHSOracle(DualOracle):
    """Provably Admissible Operator-Counting / Fact-Landmark LP Oracle for Costed Blocksworld.

    Variables: y_{b,d} >= 0 = number of times block b is moved onto destination d.
    Every constraint below is a necessary condition satisfied by the operator count vector
    of ANY valid plan reaching goal_on from current_on:
      1. If block b is currently NOT well-placed (on[b] != goal_on[b] OR some ancestor below b
         is not well-placed): block b MUST execute move(b -> goal_on[b]) at least once:
         y_{b, goal_on[b]} >= 1.
      2. If block b currently sits on goal_on[b] AND some ancestor below b is not well-placed:
         block b must first move OFF goal_on[b] before moving back:
         sum_{d != goal_on[b]} y_{b, d} >= 1.
      3. Clear-top landmark: if block x needs to move (is not well-placed) OR needs to become
         clear to receive its goal child g_child (where on[g_child] != x), then any block a
         currently sitting directly on x must move off x at least once:
         sum_{d != x} y_{a, d} >= 1.
      4. Depth-limit feasibility: minimum required total moves (sum y_{b,d}) <= max_depth - depth.
    """

    def __init__(self, instance: CostedBlocksworldInstance) -> None:
        self.instance = instance

    def _well_placed_set(self, on: dict[str, str]) -> set[str]:
        """A block b is well-placed iff b and every block below it matches goal_on."""
        goal = self.instance.goal_on
        memo: dict[str, bool] = {}

        def is_wp(b: str) -> bool:
            if b == TABLE:
                return True
            if b in memo:
                return memo[b]
            res = (on[b] == goal[b]) and is_wp(on[b])
            memo[b] = res
            return res

        return {b for b in on if is_wp(b)}

    def bound(self, state: PartialState) -> BoundResult:
        t0 = time.perf_counter()
        inst = self.instance

        on = dict(inst.init_on)
        for d in state.decisions:
            _, b, dest = parse_bw_decision_id(d.decision_id)
            on[b] = dest

        if on == inst.goal_on:
            return BoundResult(
                feasible=True,
                lower_bound=state.prefix_cost,
                solve_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        rem_depth = inst.max_depth - state.depth
        if rem_depth <= 0:
            return BoundResult(
                feasible=False,
                lower_bound=float("inf"),
                solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                reason="depth_exhausted",
            )

        well_placed = self._well_placed_set(on)
        blocks = inst.blocks

        # Build Operator-Counting LP in HiGHS
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)

        var_idx: dict[tuple[str, str], int] = {}
        costs: list[float] = []
        for b in blocks:
            for d in [TABLE] + [x for x in blocks if x != b]:
                if (b, d) in inst.forbidden_stacks:
                    continue
                var_idx[(b, d)] = len(costs)
                costs.append(inst.move_costs[(b, d)])

        n_vars = len(costs)
        h.addVars(n_vars, [0.0] * n_vars, [highspy.kHighsInf] * n_vars)
        h.changeColsCost(n_vars, list(range(n_vars)), costs)

        # Constraint 4: Total remaining moves <= rem_depth
        h.addRow(0.0, float(rem_depth), n_vars, list(range(n_vars)), [1.0] * n_vars)

        # Constraint 1 & 2: Misplaced blocks must move to goal_on[b] (and off first if currently there)
        for b in blocks:
            if b not in well_placed:
                g_sup = inst.goal_on[b]
                if (b, g_sup) not in var_idx:
                    return BoundResult(
                        feasible=False,
                        lower_bound=float("inf"),
                        solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                        reason=f"forbidden_goal_move_{b}_{g_sup}",
                    )
                h.addRow(1.0, highspy.kHighsInf, 1, [var_idx[(b, g_sup)]], [1.0])

                if on[b] == g_sup:
                    # Must move off g_sup at least once before returning
                    off_idxs = [
                        var_idx[(b, d)]
                        for d in [TABLE] + [x for x in blocks if x != b]
                        if d != g_sup and (b, d) in var_idx
                    ]
                    if not off_idxs:
                        return BoundResult(
                            feasible=False,
                            lower_bound=float("inf"),
                            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                            reason=f"trapped_{b}",
                        )
                    h.addRow(1.0, highspy.kHighsInf, len(off_idxs), off_idxs, [1.0] * len(off_idxs))

        # Constraint 3: Clear-top landmark (any block sitting above a block that must move/receive)
        child_of: dict[str, str] = {sup: blk for blk, sup in on.items() if sup != TABLE}
        needs_clear: set[str] = {b for b in blocks if b not in well_placed}
        for b in blocks:
            g_sup = inst.goal_on[b]
            if g_sup != TABLE and on[b] != g_sup:
                needs_clear.add(g_sup)

        for x in needs_clear:
            cur = child_of.get(x)
            while cur is not None:
                # `cur` currently blocks `x`; `cur` must move off `on[cur]` at least once
                off_idxs = [
                    var_idx[(cur, d)]
                    for d in [TABLE] + [z for z in blocks if z != cur]
                    if d != on[cur] and (cur, d) in var_idx
                ]
                if off_idxs:
                    h.addRow(1.0, highspy.kHighsInf, len(off_idxs), off_idxs, [1.0] * len(off_idxs))
                cur = child_of.get(cur)

        h.run()
        status = h.getModelStatus()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if status == highspy.HighsModelStatus.kInfeasible:
            return BoundResult(
                feasible=False,
                lower_bound=float("inf"),
                solve_time_ms=elapsed_ms,
                reason="operator_lp_infeasible",
            )
        if status != highspy.HighsModelStatus.kOptimal:
            return BoundResult(
                feasible=True,
                lower_bound=state.prefix_cost,
                solve_time_ms=elapsed_ms,
            )

        obj = float(h.getObjectiveValue())
        return BoundResult(
            feasible=True,
            lower_bound=state.prefix_cost + obj,
            solve_time_ms=elapsed_ms,
        )

    def extract_feasibility_core(
        self, state: PartialState, bound_result: BoundResult
    ) -> frozenset[str] | None:
        return state.decision_ids if state.decisions else None

    def extract_optimality_core(
        self,
        state: PartialState,
        z_inc: float,
        bound_result: BoundResult,
        eps: float = 1e-6,
    ) -> tuple[frozenset[str], float] | None:
        if not state.decisions or bound_result.lower_bound < z_inc - eps:
            return None
        return state.decision_ids, bound_result.lower_bound
