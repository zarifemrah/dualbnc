"""Admissibility & zero-optimality-loss tests for NATURAL PLAN Meeting Planning."""

from __future__ import annotations

from src.benchmarks.meeting_planning import (
    MeetingPlanningHiGHSOracle,
    MeetingPlanningProblem,
    load_natural_plan_meeting,
)
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.llm.proposer import MockProposer


def test_meeting_planning_lp_admissibility_and_dualbnc_soundness() -> None:
    """Verify DualBnC-Full certifies exact optimal_missed on 20 official NATURAL PLAN N=7 instances."""
    instances = load_natural_plan_meeting(num_people=7, limit=20, solve_exact=True)
    assert len(instances) == 20

    nodes_cdcl = 0
    nodes_dualbnc = 0

    for idx, inst in enumerate(instances):
        assert inst.optimal_missed is not None
        z_star = float(inst.optimal_missed)
        prob = MeetingPlanningProblem(inst)
        oracle = MeetingPlanningHiGHSOracle(inst)

        res_full = DualBnCEngine(
            problem=prob,
            oracle=oracle,
            proposer=MockProposer(noise_std=5.0, tokens_per_call=120, seed=idx),
            config=DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=True,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_dominance_cuts=True,
                beam_width=10,
                token_budget=500_000,
                max_nodes=10_000,
            ),
        ).solve()
        assert res_full.feasible and res_full.certified_optimal
        assert abs(res_full.best_cost - z_star) < 1e-5, (
            f"Soundness violation on {inst.instance_id}: {res_full.best_cost} != {z_star}"
        )
        nodes_dualbnc += res_full.stats.nodes_expanded

        res_cdcl = DualBnCEngine(
            problem=prob,
            oracle=oracle,
            proposer=MockProposer(noise_std=5.0, tokens_per_call=120, seed=idx),
            config=DualBnCConfig(
                use_dual_bounds=False,
                use_feas_cuts=True,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_dominance_cuts=False,
                node_selection="dfs",
                beam_width=10,
                token_budget=500_000,
                max_nodes=2_000,
            ),
        ).solve()
        nodes_cdcl += res_cdcl.stats.nodes_expanded

    print(
        f"\n[Natural Plan Meeting N=7 (20x)] Nodes expanded: "
        f"Feas-CDCL={nodes_cdcl} | DualBnC-Full={nodes_dualbnc}"
    )
    assert nodes_dualbnc < nodes_cdcl
