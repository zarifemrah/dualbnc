"""DualBnCEngine: MIP-native Branch-and-Cut test-time search over LLM reasoning."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Literal

from src.core.cut_store import CutStore
from src.core.problem import PartialState, SemanticCombinatorialProblem
from src.core.search_node import SearchNode
from src.llm.proposer import DecisionProposer
from src.oracles.base import DualOracle


@dataclass
class DualBnCConfig:
    """Configuration flags supporting clean ablations of every DualBnC component."""

    use_dual_bounds: bool = True
    use_feas_cuts: bool = True
    use_opt_cuts: bool = True
    use_linear_benders_cuts: bool = True
    use_rc_fixing: bool = True
    use_dominance_cuts: bool = True
    use_prompt_cuts: bool = True
    max_prompt_cuts: int = 5
    node_selection: Literal["diving_best_bound", "best_bound", "dfs"] = "diving_best_bound"
    dive_steps_after_incumbent: int = 3
    token_budget: int = 16_000
    max_nodes: int = 5_000
    beam_width: int = 4
    eps: float = 1e-6


@dataclass
class SearchStats:
    """Comprehensive telemetry for Pareto scaling, pruning breakdowns, and wall-clock splits."""

    tokens_generated: int = 0
    prompt_tokens: int = 0
    llm_calls: int = 0
    nodes_created: int = 0
    nodes_expanded: int = 0
    complete_evaluated: int = 0
    fathomed_semantic_infeas: int = 0
    fathomed_lp_infeas: int = 0
    fathomed_dual_bound: int = 0
    fathomed_feas_cut: int = 0
    fathomed_opt_cut: int = 0
    fathomed_benders_cut: int = 0
    fathomed_rc_fixed: int = 0
    fathomed_dominance: int = 0
    feas_cuts_added: int = 0
    opt_cuts_added: int = 0
    benders_cuts_added: int = 0
    oracle_calls: int = 0
    cut_oracle_calls: int = 0
    oracle_time_ms: float = 0.0
    cut_extract_time_ms: float = 0.0
    llm_time_ms: float = 0.0
    total_time_ms: float = 0.0
    # Anytime trajectory: list of (tokens_generated, z_inc, z_lb)
    trajectory: list[tuple[int, float, float]] = field(default_factory=list)


@dataclass
class SearchResult:
    """Final output of DualBnCEngine.solve()."""

    instance_id: str
    feasible: bool
    best_cost: float
    best_state: PartialState | None
    global_lower_bound: float
    optimality_gap: float
    certified_optimal: bool
    stopped_by_budget: bool
    stats: SearchStats
    branching_truncated: bool = False


class DualBnCEngine:
    """MIP-native Dual-Bounded Branch-and-Cut engine."""

    def __init__(
        self,
        problem: SemanticCombinatorialProblem,
        oracle: DualOracle,
        proposer: DecisionProposer,
        config: DualBnCConfig | None = None,
    ) -> None:
        self.problem = problem
        self.oracle = oracle
        self.proposer = proposer
        self.config = config or DualBnCConfig()
        self.cut_store = CutStore(eps=self.config.eps)

    def solve(self) -> SearchResult:
        t_wall_start = time.perf_counter()
        cfg = self.config
        stats = SearchStats()

        self.proposer.prepare_instance(self.problem)

        z_inc = float("inf")
        best_state: PartialState | None = None
        stopped_by_budget = False
        branching_truncated = False

        # Evaluate root node
        root_state = PartialState()
        root_lb = -float("inf")
        if cfg.use_dual_bounds or cfg.use_feas_cuts:
            t0 = time.perf_counter()
            root_bound = self.oracle.bound(root_state)
            stats.oracle_calls += 1
            stats.oracle_time_ms += (time.perf_counter() - t0) * 1000.0
            if not root_bound.feasible:
                stats.fathomed_lp_infeas += 1
                stats.total_time_ms = (time.perf_counter() - t_wall_start) * 1000.0
                return SearchResult(
                    instance_id=self.problem.instance_id,
                    feasible=False,
                    best_cost=float("inf"),
                    best_state=None,
                    global_lower_bound=float("inf"),
                    optimality_gap=0.0,
                    certified_optimal=True,
                    stopped_by_budget=False,
                    stats=stats,
                )
            root_lb = root_bound.lower_bound if cfg.use_dual_bounds else -float("inf")

        next_node_id = 1
        root_node = SearchNode(
            node_id=0,
            parent_id=None,
            state=root_state,
            lower_bound=root_lb,
            log_prob=0.0,
        )
        stats.nodes_created = 1

        # Open frontier structures:
        # - open_heap: min-heap of (priority_key, node) for best-bound selection
        # - dive_stack: LIFO stack for diving phases
        # - active_nodes: dict[node_id -> SearchNode] to track live unpopped nodes cleanly
        open_heap: list[tuple[tuple[float, float, int], SearchNode]] = []
        dive_stack: list[SearchNode] = []
        active_nodes: dict[int, SearchNode] = {}

        def push_node(node: SearchNode, to_dive: bool = False) -> None:
            active_nodes[node.node_id] = node
            heapq.heappush(open_heap, (node.priority_key(), node))
            if to_dive:
                dive_stack.append(node)

        def pop_best_bound() -> SearchNode | None:
            while open_heap:
                _, node = heapq.heappop(open_heap)
                if node.node_id in active_nodes:
                    del active_nodes[node.node_id]
                    return node
            return None

        def pop_dive() -> SearchNode | None:
            while dive_stack:
                node = dive_stack.pop()
                if node.node_id in active_nodes:
                    del active_nodes[node.node_id]
                    return node
            return None

        def current_global_lb() -> float:
            if not active_nodes:
                return z_inc
            min_open = min(n.lower_bound for n in active_nodes.values())
            return min(min_open, z_inc)

        push_node(root_node, to_dive=True)
        stats.trajectory.append((0, z_inc, root_lb))

        dive_counter = 0

        while active_nodes:
            if stats.nodes_expanded >= cfg.max_nodes:
                stopped_by_budget = True
                break

            # Select next node according to MIP node selection strategy
            node: SearchNode | None = None
            if cfg.node_selection == "dfs":
                node = pop_dive() or pop_best_bound()
            elif cfg.node_selection == "best_bound":
                node = pop_best_bound()
            else:
                # diving_best_bound: plunge to first incumbent, then alternate short dives & best-bound
                if z_inc == float("inf") or dive_counter < cfg.dive_steps_after_incumbent:
                    node = pop_dive()
                    if node is not None:
                        dive_counter += 1
                    else:
                        dive_counter = 0
                        node = pop_best_bound()
                else:
                    dive_counter = 0
                    node = pop_best_bound()

            if node is None:
                break

            # 1. Re-check dual bound against latest incumbent z_inc
            if cfg.use_dual_bounds and node.lower_bound >= z_inc - cfg.eps:
                stats.fathomed_dual_bound += 1
                if cfg.use_opt_cuts and node.state.decisions:
                    self._maybe_extract_opt_cuts(node.state, z_inc, stats)
                continue

            # 2. Re-check CutStore against latest learned cuts & state-dominance table
            if cfg.use_dominance_cuts:
                sig = self.problem.state_signature(node.state)
                if self.cut_store.check_strict_dominance(sig, node.state.prefix_cost):
                    stats.fathomed_dominance += 1
                    continue
            if cfg.use_feas_cuts or cfg.use_opt_cuts:
                is_cut, cut_type, _ = self.cut_store.check_state(
                    node.state.decision_ids, node.state.prefix_cost, z_inc
                )
                if is_cut:
                    self._record_cut_fathom(cut_type, stats)
                    continue

            # 3. Complete leaf evaluation
            if self.problem.is_complete(node.state):
                stats.complete_evaluated += 1
                feas, total_cost, conflict_core, reason = self.problem.evaluate_complete(node.state)
                if feas:
                    if total_cost < z_inc - cfg.eps:
                        z_inc = total_cost
                        best_state = node.state
                        stats.trajectory.append((stats.tokens_generated, z_inc, current_global_lb()))
                else:
                    stats.fathomed_semantic_infeas += 1
                    if cfg.use_feas_cuts and conflict_core:
                        if self.cut_store.add_feasibility_cut(conflict_core, reason=reason, source="leaf"):
                            stats.feas_cuts_added += 1
                continue

            # 4. Internal node: hard controller pre-filtering BEFORE calling LLM
            raw_candidates = self.problem.candidate_decisions(node.state)
            filtered_candidates = []
            for cand in raw_candidates:
                if cfg.use_rc_fixing and cand.decision_id in node.fixed_out:
                    stats.fathomed_rc_fixed += 1
                    continue
                if cfg.use_feas_cuts or cfg.use_opt_cuts:
                    is_cut, cut_type = self.cut_store.is_candidate_cut(
                        node.state.decision_ids, cand, node.state.prefix_cost, z_inc
                    )
                    if is_cut:
                        self._record_cut_fathom(cut_type, stats)
                        continue
                filtered_candidates.append(cand)

            if not filtered_candidates:
                continue

            # 5. Token budget check before LLM invocation
            if stats.tokens_generated >= cfg.token_budget:
                # Put node back so global_lb accounts for it
                push_node(node, to_dive=False)
                stopped_by_budget = True
                break

            active_prompt_cuts = (
                self.cut_store.get_relevant_cuts_for_prompt(
                    node.state.decision_ids,
                    z_inc,
                    max_cuts=cfg.max_prompt_cuts,
                    formatter=self.problem.format_decision,
                )
                if cfg.use_prompt_cuts
                else []
            )

            stats.nodes_expanded += 1
            prop_res = self.proposer.propose(
                problem=self.problem,
                state=node.state,
                candidates=filtered_candidates,
                active_cuts=active_prompt_cuts,
                z_inc=z_inc,
                k=cfg.beam_width,
            )
            stats.tokens_generated += prop_res.tokens_generated
            stats.prompt_tokens += prop_res.prompt_tokens
            stats.llm_time_ms += prop_res.latency_ms
            if prop_res.tokens_generated > 0:
                stats.llm_calls += 1
            if len(prop_res.proposals) < len(filtered_candidates):
                branching_truncated = True

            # 6. Evaluate proposed children (push in reverse priority for dive_stack so best is popped first)
            surviving_children: list[SearchNode] = []
            for cand, lp in prop_res.proposals:
                child_state = node.state.extend(cand)

                # 6a. Semantic check Psi_sem(child_state)
                sem_ok, sem_core, sem_reason = self.problem.check_semantic(child_state)
                if not sem_ok:
                    stats.fathomed_semantic_infeas += 1
                    if cfg.use_feas_cuts and sem_core:
                        if self.cut_store.add_feasibility_cut(
                            sem_core, reason=sem_reason, source="semantic"
                        ):
                            stats.feas_cuts_added += 1
                    continue

                # 6b. State-Dominance / Transposition Cut (after semantic validity verified!)
                child_sig = (
                    self.problem.state_signature(child_state) if cfg.use_dominance_cuts else None
                )
                if child_sig is not None and self.cut_store.check_and_register_dominance(
                    child_sig, child_state.prefix_cost
                ):
                    stats.fathomed_dominance += 1
                    continue

                # 6c. Check CutStore (may have been updated by sibling just evaluated!)
                if cfg.use_feas_cuts or cfg.use_opt_cuts:
                    is_cut, cut_type, _ = self.cut_store.check_state(
                        child_state.decision_ids, child_state.prefix_cost, z_inc
                    )
                    if is_cut:
                        self._record_cut_fathom(cut_type, stats)
                        continue

                # 6d. Admissible Dual Bounding Oracle
                child_lb = node.lower_bound
                child_fixed_out = node.fixed_out
                if cfg.use_dual_bounds or cfg.use_feas_cuts:
                    t0 = time.perf_counter()
                    bres = self.oracle.bound(child_state)
                    stats.oracle_calls += 1
                    stats.oracle_time_ms += (time.perf_counter() - t0) * 1000.0

                    if not bres.feasible:
                        stats.fathomed_lp_infeas += 1
                        if child_sig is not None:
                            self.cut_store.mark_signature_infeasible(child_sig)
                        if cfg.use_feas_cuts:
                            tc = time.perf_counter()
                            prev_calls = getattr(self.oracle, "cut_lp_calls", 0)
                            core = self.oracle.extract_feasibility_core(child_state, bres)
                            stats.cut_oracle_calls += getattr(self.oracle, "cut_lp_calls", 0) - prev_calls
                            stats.cut_extract_time_ms += (time.perf_counter() - tc) * 1000.0
                            if core and self.cut_store.add_feasibility_cut(
                                core, reason=bres.reason or "lp_infeas", source="lp"
                            ):
                                stats.feas_cuts_added += 1
                        continue

                    if cfg.use_dual_bounds:
                        child_lb = max(node.lower_bound, bres.lower_bound)
                        if child_lb >= z_inc - cfg.eps:
                            stats.fathomed_dual_bound += 1
                            if cfg.use_opt_cuts:
                                tc = time.perf_counter()
                                prev_calls = getattr(self.oracle, "cut_lp_calls", 0)
                                opt_core = self.oracle.extract_optimality_core(
                                    child_state, z_inc, bres, eps=cfg.eps
                                )
                                stats.cut_oracle_calls += getattr(self.oracle, "cut_lp_calls", 0) - prev_calls
                                stats.cut_extract_time_ms += (time.perf_counter() - tc) * 1000.0
                                if opt_core is not None:
                                    core_ids, tau = opt_core
                                    if self.cut_store.add_optimality_cut(
                                        core_ids, bound_value=tau, reason="bound_core"
                                    ):
                                        stats.opt_cuts_added += 1
                                if cfg.use_linear_benders_cuts:
                                    bcut = self.oracle.extract_linear_benders_cut(child_state, bres)
                                    if bcut is not None:
                                        self.cut_store.add_benders_cut(bcut)
                                        stats.benders_cuts_added += 1
                            continue

                        # Reduced-cost variable fixing within this subtree
                        if cfg.use_rc_fixing and z_inc < float("inf") and bres.reduced_costs:
                            newly_fixed = {
                                did
                                for did, rc in bres.reduced_costs.items()
                                if child_lb + rc >= z_inc - cfg.eps
                            }
                            if newly_fixed:
                                child_fixed_out = child_fixed_out | newly_fixed

                child_node = SearchNode(
                    node_id=next_node_id,
                    parent_id=node.node_id,
                    state=child_state,
                    lower_bound=child_lb,
                    log_prob=node.log_prob + lp,
                    fixed_out=child_fixed_out,
                )
                next_node_id += 1
                stats.nodes_created += 1
                surviving_children.append(child_node)

            # Push surviving children: sort by (lower_bound, -log_prob) so best child sits on top of dive_stack
            surviving_children.sort(key=lambda n: (n.lower_bound, -n.log_prob), reverse=True)
            for child in surviving_children:
                push_node(child, to_dive=True)

        global_lb = (
            current_global_lb()
            if (cfg.use_dual_bounds and not branching_truncated)
            else -float("inf")
        )
        certified_optimal = (
            (not stopped_by_budget) and (not branching_truncated) and (len(active_nodes) == 0)
        )
        if certified_optimal and z_inc < float("inf"):
            global_lb = z_inc

        if z_inc < float("inf") and global_lb > -float("inf"):
            gap = max(0.0, (z_inc - global_lb) / max(abs(z_inc), 1e-9))
        else:
            gap = float("inf")

        stats.trajectory.append((stats.tokens_generated, z_inc, global_lb))
        stats.total_time_ms = (time.perf_counter() - t_wall_start) * 1000.0

        return SearchResult(
            instance_id=self.problem.instance_id,
            feasible=(best_state is not None),
            best_cost=z_inc,
            best_state=best_state,
            global_lower_bound=global_lb,
            optimality_gap=gap,
            certified_optimal=certified_optimal,
            stopped_by_budget=stopped_by_budget,
            stats=stats,
            branching_truncated=branching_truncated,
        )

    def _maybe_extract_opt_cuts(
        self, state: PartialState, z_inc: float, stats: SearchStats
    ) -> None:
        t0 = time.perf_counter()
        bres = self.oracle.bound(state)
        stats.oracle_calls += 1
        stats.oracle_time_ms += (time.perf_counter() - t0) * 1000.0
        if not bres.feasible:
            return
        tc = time.perf_counter()
        prev_calls = getattr(self.oracle, "cut_lp_calls", 0)
        opt_core = self.oracle.extract_optimality_core(state, z_inc, bres, eps=self.config.eps)
        stats.cut_oracle_calls += getattr(self.oracle, "cut_lp_calls", 0) - prev_calls
        stats.cut_extract_time_ms += (time.perf_counter() - tc) * 1000.0
        if opt_core is not None:
            core_ids, tau = opt_core
            if self.cut_store.add_optimality_cut(core_ids, bound_value=tau, reason="recheck_bound_core"):
                stats.opt_cuts_added += 1

    @staticmethod
    def _record_cut_fathom(cut_type: str | None, stats: SearchStats) -> None:
        if cut_type == "feas_cut":
            stats.fathomed_feas_cut += 1
        elif cut_type == "opt_cut":
            stats.fathomed_opt_cut += 1
        elif cut_type == "benders_cut":
            stats.fathomed_benders_cut += 1
