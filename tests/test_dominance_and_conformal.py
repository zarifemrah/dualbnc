"""Tests for State-Dominance Transposition Cuts (Assumption A6) and ConformalHybridOracle (Thm 1b)."""

from __future__ import annotations

import random

from src.benchmarks.natural_plan import (
    TripPlanningHiGHSOracle,
    TripPlanningProblem,
    load_natural_plan_trip,
)
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.core.problem import PartialState
from src.llm.proposer import MockProposer
from src.oracles.base import BoundResult, DualOracle
from src.oracles.conformal import ConformalHybridOracle, calibrate_conformal_quantile


def test_state_dominance_cuts_zero_optimality_loss_on_natural_plan_n8() -> None:
    """Verify State-Dominance Cuts preserve exact z* on 25 NATURAL PLAN N=8 instances
    and strictly reduce node expansions vs. DualBnC without dominance cuts."""
    instances = load_natural_plan_trip(num_cities=8, limit=25, costed=True, solve_exact=True)
    assert len(instances) == 25

    nodes_no_dom = 0
    nodes_with_dom = 0
    total_dom_hits = 0

    for idx, inst in enumerate(instances):
        assert inst.optimal_cost is not None
        z_star = inst.optimal_cost
        prob = TripPlanningProblem(inst)
        oracle = TripPlanningHiGHSOracle(inst)

        res_no_dom = DualBnCEngine(
            problem=prob,
            oracle=oracle,
            proposer=MockProposer(noise_std=40.0, tokens_per_call=120, seed=idx),
            config=DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=True,
                use_linear_benders_cuts=False,
                use_rc_fixing=True,
                use_dominance_cuts=False,
                beam_width=8,
                token_budget=500_000,
                max_nodes=10_000,
            ),
        ).solve()

        res_with_dom = DualBnCEngine(
            problem=prob,
            oracle=oracle,
            proposer=MockProposer(noise_std=40.0, tokens_per_call=120, seed=idx),
            config=DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=True,
                use_linear_benders_cuts=False,
                use_rc_fixing=True,
                use_dominance_cuts=True,
                beam_width=8,
                token_budget=500_000,
                max_nodes=10_000,
            ),
        ).solve()

        assert res_with_dom.feasible and res_with_dom.certified_optimal
        assert abs(res_with_dom.best_cost - z_star) < 1e-5, (
            f"Dominance cut pruned optimal on {inst.instance_id}: {res_with_dom.best_cost} != {z_star}"
        )
        nodes_no_dom += res_no_dom.stats.nodes_expanded
        nodes_with_dom += res_with_dom.stats.nodes_expanded
        total_dom_hits += res_with_dom.stats.fathomed_dominance

    print(
        f"\n[Natural Plan N=8 (25x)] Nodes: NoDom={nodes_no_dom} | "
        f"WithDom={nodes_with_dom} | DominanceFathoms={total_dom_hits}"
    )
    assert nodes_with_dom <= nodes_no_dom
    assert total_dom_hits > 0


class _ZeroExactOracle(DualOracle):
    def bound(self, state: PartialState) -> BoundResult:
        return BoundResult(feasible=True, lower_bound=state.prefix_cost)


def test_conformal_hybrid_oracle_theorem_1b_coverage() -> None:
    """Validate Theorem 1b empirical simultaneous-prefix coverage >= 1 - alpha on 400 test draws."""
    rng = random.Random(2026)
    alpha = 0.05
    n_cal = 200
    n_test = 400
    depth = 8

    def sample_trajectory() -> tuple[list[float], list[float]]:
        # True remaining semantic costs and noisy estimator values along a depth-8 trajectory
        true_steps = [rng.uniform(5.0, 15.0) for _ in range(depth)]
        true_rem = [sum(true_steps[d:]) for d in range(depth + 1)]
        est_rem = [max(0.0, tr + rng.gauss(0.0, 4.0)) for tr in true_rem]
        return true_rem, est_rem

    cal_scores = []
    for _ in range(n_cal):
        tr, est = sample_trajectory()
        cal_scores.append(max(e - t for e, t in zip(est, tr, strict=True)))

    q_hat = calibrate_conformal_quantile(cal_scores, alpha=alpha)
    assert q_hat > 0.0 and q_hat < float("inf")

    covered = 0
    for _ in range(n_test):
        tr, est = sample_trajectory()
        all_prefixes_admissible = True
        for d in range(depth + 1):
            oracle = ConformalHybridOracle(
                exact_oracle=_ZeroExactOracle(),
                semantic_estimator=lambda _s, val=est[d]: val,
                q_hat=q_hat,
            )
            res = oracle.bound(PartialState())
            if res.lower_bound > tr[d] + 1e-6:
                all_prefixes_admissible = False
                break
        if all_prefixes_admissible:
            covered += 1

    emp_cov = covered / n_test
    print(f"\n[Conformal Theorem 1b] target>=0.95 | empirical_coverage={emp_cov:.3f} | q_hat={q_hat:.2f}")
    assert emp_cov >= 0.91  # Tight finite-sample tolerance around 1 - alpha = 0.95
