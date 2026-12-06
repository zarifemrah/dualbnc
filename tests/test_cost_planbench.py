"""Admissibility & zero-optimality-loss tests for Suite C: Cost-Aware PlanBench (Blocksworld)."""

from __future__ import annotations

from src.benchmarks.cost_planbench import (
    BlocksworldHiGHSOracle,
    CostedBlocksworldProblem,
    generate_blocksworld_instance,
    make_bw_decision_id,
)
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.core.problem import PartialState
from src.llm.proposer import MockProposer


def test_blocksworld_operator_lp_admissibility_and_dualbnc_soundness() -> None:
    """Verify Operator-Counting LP admissibility along optimal plans + exact DualBnC certification."""
    nodes_cdcl = 0
    nodes_dualbnc = 0

    for seed in range(20):
        inst = generate_blocksworld_instance(
            instance_id=f"bw5_{seed}",
            num_blocks=5,
            num_forbidden_stacks=2,
            max_depth=8,
            seed=7000 + seed,
        )
        assert inst.optimal_cost is not None and inst.optimal_plan is not None
        z_star = inst.optimal_cost
        prob = CostedBlocksworldProblem(inst)
        oracle = BlocksworldHiGHSOracle(inst)

        # 1. Verify admissibility along every prefix of exact Dijkstra optimal plan
        state = PartialState()
        for stage, (b, dest) in enumerate(inst.optimal_plan):
            res = oracle.bound(state)
            assert res.feasible, f"Oracle infeasible on optimal prefix seed={seed}@{stage}"
            assert res.lower_bound <= z_star + 1e-5, (
                f"Admissibility violated seed={seed}@{stage}: lb={res.lower_bound} > z*={z_star}"
            )
            cands = {c.decision_id: c for c in prob.candidate_decisions(state)}
            did = make_bw_decision_id(stage, b, dest)
            assert did in cands
            state = state.extend(cands[did])

        assert prob.is_complete(state)
        assert abs(state.prefix_cost - z_star) < 1e-5

        # 2. Verify DualBnC-Full certifies exact z* with zero optimality loss
        res_full = DualBnCEngine(
            problem=prob,
            oracle=oracle,
            proposer=MockProposer(noise_std=10.0, tokens_per_call=120, seed=seed),
            config=DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=True,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_dominance_cuts=True,
                beam_width=25,
                token_budget=500_000,
                max_nodes=10_000,
            ),
        ).solve()
        assert res_full.feasible and res_full.certified_optimal
        assert abs(res_full.best_cost - z_star) < 1e-5, (
            f"Soundness violation on bw5_{seed}: {res_full.best_cost} != {z_star}"
        )
        nodes_dualbnc += res_full.stats.nodes_expanded

        # 3. Compare against Feas-CDCL (budgeted to 500 nodes to keep test fast)
        res_cdcl = DualBnCEngine(
            problem=prob,
            oracle=oracle,
            proposer=MockProposer(noise_std=10.0, tokens_per_call=120, seed=seed),
            config=DualBnCConfig(
                use_dual_bounds=False,
                use_feas_cuts=True,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_dominance_cuts=False,
                node_selection="dfs",
                beam_width=25,
                token_budget=60_000,
                max_nodes=500,
            ),
        ).solve()
        nodes_cdcl += res_cdcl.stats.nodes_expanded

    print(
        f"\n[Costed Blocksworld 5-blocks (20x)] Nodes expanded: "
        f"Feas-CDCL(capped)={nodes_cdcl} | DualBnC-Full(exact)={nodes_dualbnc}"
    )
    assert nodes_dualbnc < nodes_cdcl
