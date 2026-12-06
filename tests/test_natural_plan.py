"""Tests for NATURAL PLAN Trip Planning parser, LP admissibility, and DualBnC soundness."""

from __future__ import annotations

import json
from pathlib import Path

from src.benchmarks.natural_plan import (
    TripPlanningHiGHSOracle,
    TripPlanningProblem,
    load_natural_plan_trip,
    make_trip_decision_id,
    parse_trip_planning_entry,
)
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.core.problem import Decision, PartialState
from src.llm.proposer import MockProposer


def test_natural_plan_parser_100pct_golden_validity() -> None:
    """Every official N=6,7,8 golden_plan in trip_planning.json must parse and validate cleanly."""
    data = json.loads(Path("data/natural_plan/trip_planning.json").read_text())
    checked = 0
    for key, entry in data.items():
        if int(entry["num_cities"]) not in (6, 7, 8):
            continue
        inst = parse_trip_planning_entry(key, entry, costed=True)
        prob = TripPlanningProblem(inst)

        state = PartialState()
        for stage, city in enumerate(inst.golden_order):
            cands = {c.decision_id: c for c in prob.candidate_decisions(state)}
            did = make_trip_decision_id(stage, city)
            assert did in cands, f"Golden city {city} missing at stage {stage} in {key}"
            state = state.extend(cands[did])

        feas, cost, _, reason = prob.evaluate_complete(state)
        assert feas, f"Official golden plan failed validation on {key}: {reason}"
        assert cost > 0
        checked += 1

    assert checked == 600


def test_trip_planning_lp_admissibility_and_dualbnc_soundness() -> None:
    """Verify LP admissibility along optimal prefixes + exact DualBnC certification on N=6."""
    instances = load_natural_plan_trip(num_cities=6, limit=15, costed=True, solve_exact=True)
    assert len(instances) == 15

    total_nodes_cdcl = 0
    total_nodes_dualbnc = 0

    for idx, inst in enumerate(instances):
        assert inst.optimal_cost is not None and inst.optimal_order is not None
        z_star = inst.optimal_cost
        prob = TripPlanningProblem(inst)
        oracle = TripPlanningHiGHSOracle(inst)

        # 1. Verify admissibility along every prefix of optimal tour
        state = PartialState()
        prev_lb = -float("inf")
        for stage, city in enumerate(inst.optimal_order):
            res = oracle.bound(state)
            assert res.feasible, f"Oracle marked optimal prefix infeasible on {inst.instance_id}@{stage}"
            assert res.lower_bound <= z_star + 1e-5, (
                f"Admissibility violated on {inst.instance_id}@{stage}: {res.lower_bound} > {z_star}"
            )
            assert res.lower_bound >= prev_lb - 1e-5
            prev_lb = res.lower_bound

            # Reduced-cost fixing soundness for immediate next optimal city
            opt_did = make_trip_decision_id(stage, city)
            rc = res.reduced_costs.get(opt_did, 0.0)
            assert res.lower_bound + rc <= z_star + 1e-5

            cands = {c.decision_id: c for c in prob.candidate_decisions(state)}
            state = state.extend(cands[opt_did])

        # 2. Verify DualBnC-Full certifies exact z* with zero optimality loss
        res_full = DualBnCEngine(
            problem=prob,
            oracle=oracle,
            proposer=MockProposer(noise_std=30.0, tokens_per_call=100, seed=idx),
            config=DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=True,
                use_linear_benders_cuts=False,
                use_rc_fixing=True,
                beam_width=6,
                token_budget=500_000,
                max_nodes=10_000,
            ),
        ).solve()
        assert res_full.feasible and res_full.certified_optimal
        assert abs(res_full.best_cost - z_star) < 1e-5, (
            f"Soundness violation on {inst.instance_id}: {res_full.best_cost} != {z_star}"
        )
        total_nodes_dualbnc += res_full.stats.nodes_expanded

        # 3. Compare against Feas-CDCL
        res_cdcl = DualBnCEngine(
            problem=prob,
            oracle=oracle,
            proposer=MockProposer(noise_std=30.0, tokens_per_call=100, seed=idx),
            config=DualBnCConfig(
                use_dual_bounds=False,
                use_feas_cuts=True,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                node_selection="dfs",
                beam_width=6,
                token_budget=500_000,
                max_nodes=10_000,
            ),
        ).solve()
        assert abs(res_cdcl.best_cost - z_star) < 1e-5
        total_nodes_cdcl += res_cdcl.stats.nodes_expanded

    print(
        f"\n[Natural Plan N=6 (15x)] Total nodes expanded: "
        f"Feas-CDCL={total_nodes_cdcl} | DualBnC-Full={total_nodes_dualbnc}"
    )
    assert total_nodes_dualbnc <= total_nodes_cdcl
