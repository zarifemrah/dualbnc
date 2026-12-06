"""Theorem 1 & 2 soundness tests: DualBnC never prunes z* and certifies exact optimality."""

from __future__ import annotations

from src.benchmarks.p_sco import PSCOProblem, generate_psco_instance
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.llm.proposer import MockProposer
from src.oracles.lp_highs import PSCOHiGHSOracle


def test_dualbnc_zero_optimality_loss_and_exact_certification() -> None:
    """With full branching width (beam_width = num_machines) and sufficient budget,
    DualBnC (Full) must certify EXACT z* matching CP-SAT on 25/25 instances with 0% false pruning,
    and expand strictly fewer nodes than Feas-CDCL (Theorem 2)."""
    total_nodes_dualbnc = 0
    total_nodes_feas_cdcl = 0
    total_nodes_bounds_only = 0

    for seed in range(25):
        inst = generate_psco_instance(
            instance_id=f"sound_{seed}",
            num_tasks=6,
            num_machines=4,
            num_resources=2,
            num_semantic_rules=5,
            capacity_tightness=1.20,
            seed=2000 + seed,
        )
        assert inst.optimal_cost is not None
        z_star = inst.optimal_cost
        prob = PSCOProblem(inst)

        # 1. DualBnC (Full: Bounds + Type I Feas + Type II Opt + Benders + RC Fixing)
        oracle_full = PSCOHiGHSOracle(inst)
        res_full = DualBnCEngine(
            problem=prob,
            oracle=oracle_full,
            proposer=MockProposer(noise_std=8.0, tokens_per_call=100, seed=seed),
            config=DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=True,
                use_linear_benders_cuts=True,
                use_rc_fixing=True,
                beam_width=4,
                token_budget=500_000,
                max_nodes=10_000,
            ),
        ).solve()

        assert res_full.feasible, f"Instance {seed} should be feasible"
        assert res_full.certified_optimal, f"Instance {seed} should certify optimality"
        assert abs(res_full.best_cost - z_star) < 1e-5, (
            f"Soundness violation on seed={seed}: DualBnC={res_full.best_cost} != z*={z_star}"
        )
        assert res_full.optimality_gap < 1e-5
        total_nodes_dualbnc += res_full.stats.nodes_expanded

        # 2. DualBnC (Bounds-Only: no cuts, no RC fixing)
        oracle_bo = PSCOHiGHSOracle(inst)
        res_bo = DualBnCEngine(
            problem=prob,
            oracle=oracle_bo,
            proposer=MockProposer(noise_std=8.0, tokens_per_call=100, seed=seed),
            config=DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=False,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                beam_width=4,
                token_budget=500_000,
                max_nodes=10_000,
            ),
        ).solve()
        assert abs(res_bo.best_cost - z_star) < 1e-5
        total_nodes_bounds_only += res_bo.stats.nodes_expanded

        # 3. Feas-CDCL (CORE-style: Type I feasibility cuts only, no dual optimality bounds/cuts)
        oracle_cdcl = PSCOHiGHSOracle(inst)
        res_cdcl = DualBnCEngine(
            problem=prob,
            oracle=oracle_cdcl,
            proposer=MockProposer(noise_std=8.0, tokens_per_call=100, seed=seed),
            config=DualBnCConfig(
                use_dual_bounds=False,
                use_feas_cuts=True,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                node_selection="dfs",
                beam_width=4,
                token_budget=500_000,
                max_nodes=10_000,
            ),
        ).solve()
        assert abs(res_cdcl.best_cost - z_star) < 1e-5
        total_nodes_feas_cdcl += res_cdcl.stats.nodes_expanded

    print(
        f"\n[Soundness 25x P-SCO(6x4)] Total nodes expanded: "
        f"Feas-CDCL={total_nodes_feas_cdcl} | Bounds-Only={total_nodes_bounds_only} | "
        f"DualBnC-Full={total_nodes_dualbnc}"
    )
    assert total_nodes_dualbnc < total_nodes_feas_cdcl
    assert total_nodes_dualbnc <= total_nodes_bounds_only


def test_beam_truncation_disables_optimality_certification() -> None:
    """When beam_width < |candidates|, DualBnC must flag branching_truncated and never certify optimality."""
    inst = generate_psco_instance(
        instance_id="trunc_check",
        num_tasks=5,
        num_machines=4,
        num_resources=2,
        num_semantic_rules=3,
        capacity_tightness=1.20,
        seed=2100,
    )
    prob = PSCOProblem(inst)
    oracle = PSCOHiGHSOracle(inst)
    res = DualBnCEngine(
        problem=prob,
        oracle=oracle,
        proposer=MockProposer(noise_std=8.0, tokens_per_call=100, seed=1),
        config=DualBnCConfig(
            use_dual_bounds=True,
            use_feas_cuts=True,
            use_opt_cuts=True,
            beam_width=1,  # Strictly < 4 machines -> guaranteed truncation!
            token_budget=50_000,
        ),
    ).solve()
    assert res.branching_truncated is True
    assert res.certified_optimal is False
    assert res.optimality_gap == float("inf")


def test_quickxplain_soundness_and_call_efficiency() -> None:
    """Divide-and-conquer QuickXplain must extract sound minimal cores with zero optimality loss."""
    inst = generate_psco_instance(
        instance_id="qx_sound",
        num_tasks=6,
        num_machines=4,
        num_resources=2,
        num_semantic_rules=5,
        capacity_tightness=1.20,
        seed=2003,
    )
    assert inst.optimal_cost is not None
    prob = PSCOProblem(inst)
    oracle = PSCOHiGHSOracle(inst)
    oracle.core_method = "quickxplain"
    res = DualBnCEngine(
        problem=prob,
        oracle=oracle,
        proposer=MockProposer(noise_std=8.0, tokens_per_call=100, seed=3),
        config=DualBnCConfig(
            use_dual_bounds=True,
            use_feas_cuts=True,
            use_opt_cuts=True,
            use_linear_benders_cuts=True,
            use_rc_fixing=True,
            beam_width=4,
            token_budget=500_000,
        ),
    ).solve()
    assert res.certified_optimal
    assert abs(res.best_cost - inst.optimal_cost) < 1e-5


