"""Best-of-N compute-matched baseline (independent full rollouts within token budget)."""

from __future__ import annotations

import time

from src.core.engine import SearchResult, SearchStats
from src.core.problem import PartialState, SemanticCombinatorialProblem
from src.llm.proposer import DecisionProposer


def run_best_of_n(
    problem: SemanticCombinatorialProblem,
    proposer: DecisionProposer,
    token_budget: int = 16_000,
    max_rollouts: int = 200,
) -> SearchResult:
    """Sample independent full decision trajectories until `token_budget` is exhausted."""
    t0 = time.perf_counter()
    proposer.prepare_instance(problem)
    stats = SearchStats()

    z_inc = float("inf")
    best_state: PartialState | None = None
    stats.trajectory.append((0, z_inc, -float("inf")))

    for _ in range(max_rollouts):
        if stats.tokens_generated >= token_budget:
            break
        state = PartialState()
        aborted = False
        while not problem.is_complete(state):
            if stats.tokens_generated >= token_budget:
                aborted = True
                break
            cands = problem.candidate_decisions(state)
            if not cands:
                aborted = True
                break
            stats.nodes_expanded += 1
            prop = proposer.propose(
                problem=problem,
                state=state,
                candidates=cands,
                active_cuts=[],
                z_inc=z_inc,
                k=1,
            )
            stats.tokens_generated += prop.tokens_generated
            stats.prompt_tokens += prop.prompt_tokens
            stats.llm_time_ms += prop.latency_ms
            if prop.tokens_generated > 0:
                stats.llm_calls += 1
            if not prop.proposals:
                aborted = True
                break
            state = state.extend(prop.proposals[0][0])

        if not aborted and problem.is_complete(state):
            stats.complete_evaluated += 1
            feas, cost, _, _ = problem.evaluate_complete(state)
            if feas and cost < z_inc:
                z_inc = cost
                best_state = state
                stats.trajectory.append((stats.tokens_generated, z_inc, -float("inf")))

    stats.trajectory.append((stats.tokens_generated, z_inc, -float("inf")))
    stats.total_time_ms = (time.perf_counter() - t0) * 1000.0

    return SearchResult(
        instance_id=problem.instance_id,
        feasible=(best_state is not None),
        best_cost=z_inc,
        best_state=best_state,
        global_lower_bound=-float("inf"),
        optimality_gap=float("inf"),
        certified_optimal=False,
        stopped_by_budget=(stats.tokens_generated >= token_budget),
        stats=stats,
    )
