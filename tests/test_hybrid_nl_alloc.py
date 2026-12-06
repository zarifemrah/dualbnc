"""Tests for Suite D (HybridNLAlloc) and end-to-end ConformalHybridOracle (Theorem 2)."""

from __future__ import annotations

from src.benchmarks.hybrid_nl_alloc import (
    HybridNLAllocProblem,
    HybridNLQuantitativeLPOracle,
    generate_hybrid_nl_instance,
    make_surrogate_semantic_estimator,
)
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.core.problem import PartialState
from src.llm.proposer import MockProposer
from src.oracles.conformal import ConformalHybridOracle, calibrate_conformal_quantile


def test_suite_d_exact_lp_admissibility_and_conformal_calibration() -> None:
    """Verify quantitative LP admissibility and Theorem 2 split-conformal coverage on Suite D."""
    cal_insts = [generate_hybrid_nl_instance(f"d_cal_{i}", num_workloads=7, seed=10_000 + i) for i in range(40)]
    cal_scores: list[float] = []

    for inst in cal_insts:
        prob = HybridNLAllocProblem(inst)
        exact_oracle = HybridNLQuantitativeLPOracle(inst)
        sem_est = make_surrogate_semantic_estimator(inst, noise_std=8.0, seed=555)
        assert inst.optimal_cost is not None and inst.optimal_assignment is not None

        state = PartialState()
        max_over = -float("inf")
        for d, chosen_c in enumerate(inst.optimal_assignment):
            # 1. Exact quantitative LP must be 100% admissible
            bres = exact_oracle.bound(state)
            assert bres.feasible and bres.lower_bound <= inst.optimal_cost + 1e-5
            # 2. Record semantic overestimation score at prefix d
            over = sem_est(state) - inst.optimal_sem_remaining[d]
            if over > max_over:
                max_over = over
            cands = {c.decision_id: c for c in prob.candidate_decisions(state)}
            state = state.extend(cands[f"w{d}=c{chosen_c}"])
        over_leaf = sem_est(state) - inst.optimal_sem_remaining[len(inst.optimal_assignment)]
        cal_scores.append(max(max_over, over_leaf))

    q_hat = calibrate_conformal_quantile(cal_scores, alpha=0.05)
    assert 0.0 <= q_hat < float("inf")

    # Verify end-to-end DualBnC with ConformalHybridOracle on 10 held-out test instances
    test_insts = [generate_hybrid_nl_instance(f"d_test_{i}", num_workloads=7, seed=20_000 + i) for i in range(10)]
    covered = 0
    for idx, inst in enumerate(test_insts):
        prob = HybridNLAllocProblem(inst)
        exact_oracle = HybridNLQuantitativeLPOracle(inst)
        sem_est = make_surrogate_semantic_estimator(inst, noise_std=8.0, seed=555)
        conf_oracle = ConformalHybridOracle(exact_oracle, sem_est, q_hat=q_hat)

        res = DualBnCEngine(
            prob,
            conf_oracle,
            MockProposer(noise_std=10.0, tokens_per_call=120, seed=idx),
            DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=False,  # Theorem 2 scope: bound fathoming only for conformal oracle
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_dominance_cuts=False,
                beam_width=4,
                token_budget=100_000,
            ),
        ).solve()
        assert res.feasible and inst.optimal_cost is not None
        if abs(res.best_cost - inst.optimal_cost) < 1e-5:
            covered += 1

    assert covered >= 8  # At alpha=0.05, almost all 10 held-out instances must solve to exact z*
