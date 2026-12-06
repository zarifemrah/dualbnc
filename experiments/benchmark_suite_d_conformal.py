"""Suite D (HybridNLAlloc): End-to-End Split-Conformal Hybrid Evaluation (Theorem 2).

Uses a genuine LEARNED Ridge regression surrogate h_hat_sem(P_v) trained on partial-state
workload/capacity features from an independent training split (n_train=80), calibrated via
split-conformal instance-level max-overestimation on D_cal (n_cal=100), and evaluated on
D_test (n_test=50) across:
  - Feas-CDCL (no dual bounds)
  - OLP-Proxy (uncalibrated learned surrogate + exact LP, q_hat = 0)
  - DualBnC-ExactLP (exact quantitative LP only, ignoring non-symbolic semantic residual)
  - DualBnC-Conformal (alpha=0.10) (Theorem 2: exact LP + calibrated learned surrogate)
  - DualBnC-Conformal (alpha=0.05) (Theorem 2: exact LP + calibrated learned surrogate)
  - Classical-BnC (Infra-Only, No Rubric): truly policy-blind, optimizes monetary infra cost alone
  - Classical-BnC (Leaf-Rubric, 134-node cap): policy-blind branching with leaf rubric access
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import numpy as np
from ortools.sat.python import cp_model

from src.benchmarks.hybrid_nl_alloc import (
    HybridNLAllocInstance,
    HybridNLAllocProblem,
    HybridNLQuantitativeLPOracle,
    generate_hybrid_nl_instance,
    parse_nl_decision_id,
    total_semantic_penalty,
)
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.core.problem import Decision, PartialState, SemanticCombinatorialProblem
from src.llm.proposer import DecisionProposer, MockProposer, ProposalResult
from src.oracles.conformal import ConformalHybridOracle, calibrate_conformal_quantile


def paired_bootstrap_ci(
    a: list[float], b: list[float], n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float]:
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    boots = sorted(statistics.mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return round(statistics.mean(diffs), 2), round(boots[int(0.025 * n_boot)], 2), round(boots[int(0.975 * n_boot)], 2)


def extract_semantic_features(inst: HybridNLAllocInstance, state: PartialState) -> np.ndarray:
    """Extract observable partial-state features phi(P_v) without accessing hidden penalty weights."""
    fixed = dict(parse_nl_decision_id(d.decision_id) for d in state.decisions)
    n = len(inst.workloads)
    m = len(inst.clusters)
    rem_ids = [t for t in range(n) if t not in fixed]
    if not rem_ids:
        return np.zeros(11, dtype=float)

    rem_cap = [
        [
            inst.capacities[c][q] - sum(inst.demands[t][c][q] for t, cl in fixed.items() if cl == c)
            for q in range(inst.num_resources)
        ]
        for c in range(m)
    ]

    rem_hipaa = sum(1.0 for t in rem_ids if inst.workloads[t].requires_hipaa)
    rem_gpu = sum(1.0 for t in rem_ids if inst.workloads[t].needs_low_jitter_gpu)
    rem_stateful = sum(1.0 for t in rem_ids if inst.workloads[t].stateful_critical)
    rem_sens = sum(1.0 for t in rem_ids if inst.workloads[t].sensitive_data)
    rem_untrust = sum(1.0 for t in rem_ids if inst.workloads[t].untrusted_public)

    # Demand vs. remaining capacity deficits on compliant / GPU / non-preemptible clusters
    hipaa_cpu_cap = sum(max(0.0, rem_cap[c][0]) for c in range(m) if inst.clusters[c].hipaa_compliant)
    hipaa_cpu_dem = sum(
        min(inst.demands[t][c][0] for c in range(m) if inst.clusters[c].hipaa_compliant)
        for t in rem_ids
        if inst.workloads[t].requires_hipaa
    )
    gpu_cpu_cap = sum(max(0.0, rem_cap[c][0]) for c in range(m) if inst.clusters[c].dedicated_gpu)
    gpu_cpu_dem = sum(
        min(inst.demands[t][c][0] for c in range(m) if inst.clusters[c].dedicated_gpu)
        for t in rem_ids
        if inst.workloads[t].needs_low_jitter_gpu
    )
    nonpre_cpu_cap = sum(max(0.0, rem_cap[c][0]) for c in range(m) if not inst.clusters[c].preemptible)
    nonpre_cpu_dem = sum(
        min(inst.demands[t][c][0] for c in range(m) if not inst.clusters[c].preemptible)
        for t in rem_ids
        if inst.workloads[t].stateful_critical
    )

    hipaa_shortfall = max(0.0, hipaa_cpu_dem - hipaa_cpu_cap) / 20.0
    gpu_shortfall = max(0.0, gpu_cpu_dem - gpu_cpu_cap) / 20.0
    nonpre_shortfall = max(0.0, nonpre_cpu_dem - nonpre_cpu_cap) / 20.0

    # Existing sensitive/untrusted exposure on clusters that still have capacity
    active_coloc_pressure = 0.0
    for c in range(m):
        if rem_cap[c][0] < 10.0:
            continue
        has_sens = any(inst.workloads[t].sensitive_data for t, cl in fixed.items() if cl == c)
        has_untrust = any(inst.workloads[t].untrusted_public for t, cl in fixed.items() if cl == c)
        if has_sens:
            active_coloc_pressure += rem_untrust * 0.25
        if has_untrust:
            active_coloc_pressure += rem_sens * 0.25

    return np.array(
        [
            1.0,
            len(rem_ids) / float(n),
            rem_hipaa,
            rem_gpu,
            rem_stateful,
            rem_sens * rem_untrust,
            hipaa_shortfall,
            gpu_shortfall,
            nonpre_shortfall,
            active_coloc_pressure,
            (rem_hipaa + rem_gpu) * (hipaa_shortfall + gpu_shortfall),
        ],
        dtype=float,
    )


def train_ridge_surrogate(train_insts: list[HybridNLAllocInstance], l2_reg: float = 1.0) -> np.ndarray:
    """Fit a Ridge regression surrogate h_hat_sem(P_v) = max(0, w^T phi(P_v)) on D_train."""
    xs, ys = [], []
    for inst in train_insts:
        prob = HybridNLAllocProblem(inst)
        assert inst.optimal_assignment is not None
        state = PartialState()
        for d, chosen_c in enumerate(inst.optimal_assignment):
            xs.append(extract_semantic_features(inst, state))
            ys.append(inst.optimal_sem_remaining[d])
            cands = {c.decision_id: c for c in prob.candidate_decisions(state)}
            state = state.extend(cands[f"w{d}=c{chosen_c}"])
    X = np.vstack(xs)
    y = np.array(ys, dtype=float)
    d_feat = X.shape[1]
    reg = l2_reg * np.eye(d_feat)
    reg[0, 0] = 0.0  # Do not regularize intercept
    w = np.linalg.solve(X.T @ X + reg, X.T @ y)
    return w


def make_learned_surrogate(inst: HybridNLAllocInstance, weights: np.ndarray):
    def estimate(state: PartialState) -> float:
        if state.depth >= len(inst.workloads):
            return 0.0
        return float(max(0.0, np.dot(weights, extract_semantic_features(inst, state))))

    return estimate


def solve_infra_only_classical(inst: HybridNLAllocInstance) -> tuple[float, list[int]]:
    """Truly policy-blind Classical MIP optimizing monetary infra cost f_infra(x) alone.

    Evaluates the true total cost f_infra(x) + f_sem(x) strictly post hoc.
    """
    model = cp_model.CpModel()
    n, m, q_cnt = len(inst.workloads), len(inst.clusters), inst.num_resources
    x = [[model.NewBoolVar(f"x_{t}_{c}") for c in range(m)] for t in range(n)]
    for t in range(n):
        model.Add(sum(x[t][c] for c in range(m)) == 1)
    for c in range(m):
        for q in range(q_cnt):
            model.Add(
                sum(int(round(inst.demands[t][c][q])) * x[t][c] for t in range(n))
                <= int(round(inst.capacities[c][q]))
            )
    model.Minimize(sum(int(round(inst.infra_costs[t][c])) * x[t][c] for t in range(n) for c in range(m)))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.Solve(model)
    assign = [next(c for c in range(m) if solver.Value(x[t][c]) == 1) for t in range(n)]
    true_cost = sum(inst.infra_costs[t][assign[t]] for t in range(n)) + total_semantic_penalty(inst, assign)
    return float(true_cost), assign


class PolicyBlindInfraGreedyProposer(DecisionProposer):
    """Classical zero-token proposer ranking solely by monetary infra_cost (blind to NL prose)."""

    def propose(
        self,
        problem: SemanticCombinatorialProblem,
        state: PartialState,
        candidates: list[Decision],
        active_cuts: list[str],
        z_inc: float,
        k: int = 4,
    ) -> ProposalResult:
        def infra_cost(c: Decision) -> float:
            for key, val in c.metadata:
                if key == "infra_cost":
                    return float(val)
            return c.cost

        ordered = sorted(candidates, key=lambda c: (infra_cost(c), c.decision_id))[:k]
        return ProposalResult(
            proposals=[(c, -0.1 * (i + 1)) for i, c in enumerate(ordered)],
            tokens_generated=0,
            prompt_tokens=0,
            latency_ms=0.0,
            raw_text="[policy_blind_greedy]",
        )


def main() -> None:
    n_train, n_cal, n_test = 80, 100, 50
    num_workloads = 8
    budget = 16_000

    print(f"Generating D_train={n_train}, D_cal={n_cal}, D_test={n_test} Suite D instances...")
    train_insts = [
        generate_hybrid_nl_instance(f"d_tr_{i}", num_workloads=num_workloads, seed=5_000 + i)
        for i in range(n_train)
    ]
    cal_insts = [
        generate_hybrid_nl_instance(f"d_cal_{i}", num_workloads=num_workloads, seed=10_000 + i)
        for i in range(n_cal)
    ]
    test_insts = [
        generate_hybrid_nl_instance(f"d_test_{i}", num_workloads=num_workloads, seed=20_000 + i)
        for i in range(n_test)
    ]

    # 1. Fit genuine learned Ridge surrogate on D_train
    weights = train_ridge_surrogate(train_insts, l2_reg=2.0)
    print("Trained Ridge surrogate weights:", [round(float(w), 2) for w in weights])

    # 2. Split-conformal calibration on D_cal
    cal_scores: list[float] = []
    for inst in cal_insts:
        prob = HybridNLAllocProblem(inst)
        sem_est = make_learned_surrogate(inst, weights)
        assert inst.optimal_assignment is not None
        state = PartialState()
        max_over = -float("inf")
        for d, chosen_c in enumerate(inst.optimal_assignment):
            max_over = max(max_over, sem_est(state) - inst.optimal_sem_remaining[d])
            cands = {c.decision_id: c for c in prob.candidate_decisions(state)}
            state = state.extend(cands[f"w{d}=c{chosen_c}"])
        max_over = max(max_over, sem_est(state) - inst.optimal_sem_remaining[num_workloads])
        cal_scores.append(max_over)

    q_95 = calibrate_conformal_quantile(cal_scores, alpha=0.05)
    q_90 = calibrate_conformal_quantile(cal_scores, alpha=0.10)
    print(f"Calibrated Ridge quantiles: q_0.95 = {q_95:.2f} | q_0.90 = {q_90:.2f}")

    # 3. Empirical simultaneous-prefix coverage on D_test
    cov_summary: dict[str, float] = {}
    for label, q_val in (("q_0 (Uncalibrated)", 0.0), ("alpha=0.10", q_90), ("alpha=0.05", q_95)):
        covered = 0
        for inst in test_insts:
            prob = HybridNLAllocProblem(inst)
            exact_oracle = HybridNLQuantitativeLPOracle(inst)
            conf_oracle = ConformalHybridOracle(exact_oracle, make_learned_surrogate(inst, weights), q_hat=q_val)
            assert inst.optimal_cost is not None and inst.optimal_assignment is not None
            state = PartialState()
            ok = True
            for d, chosen_c in enumerate(inst.optimal_assignment):
                if conf_oracle.bound(state).lower_bound > inst.optimal_cost + 1e-5:
                    ok = False
                    break
                cands = {c.decision_id: c for c in prob.candidate_decisions(state)}
                state = state.extend(cands[f"w{d}=c{chosen_c}"])
            if ok:
                covered += 1
        cov_summary[label] = covered / n_test
        print(f"  Simultaneous-prefix empirical coverage [{label}]: {covered}/{n_test} = {covered/n_test:.3f}")

    # 4. Evaluate all arms on D_test
    arms = [
        "Feas-CDCL",
        "OLP-Proxy (q=0)",
        "DualBnC-ExactLP",
        "DualBnC-Conformal (a=0.10)",
        "DualBnC-Conformal (a=0.05)",
        "Classical-BnC (Infra-Only)",
        "Classical-BnC (Leaf-Rubric)",
    ]

    records: list[dict] = []
    per_arm_metrics: dict[str, dict[str, list[float]]] = {}
    header = f"{'Arm':<28} | {'Opt%':>6} | {'AvgGap%':>8} | {'AvgToks':>8} | {'AvgNodes':>8} | {'FalsePrune%':>11}"
    print(f"\n--- Suite D End-to-End Search (Learned Ridge Surrogate, n_test={n_test}, B={budget}) ---")
    print(header)
    print("-" * len(header))

    summary_rows: list[dict] = []
    for arm in arms:
        opts, gaps, toks, nodes, fps = [], [], [], [], []
        for idx, inst in enumerate(test_insts):
            assert inst.optimal_cost is not None
            z_star = float(inst.optimal_cost)

            if arm == "Classical-BnC (Infra-Only)":
                true_cost, _ = solve_infra_only_classical(inst)
                is_opt = abs(true_cost - z_star) < 1e-5
                rel_gap = (true_cost - z_star) / max(abs(z_star), 1.0) * 100.0
                opts.append(100.0 if is_opt else 0.0)
                gaps.append(rel_gap)
                toks.append(0.0)
                nodes.append(1.0)
                fps.append(0.0)
                records.append(
                    {
                        "suite": "hybrid_nl_alloc",
                        "budget": budget,
                        "arm": arm,
                        "instance_id": inst.instance_id,
                        "z_star": z_star,
                        "feasible": True,
                        "optimal": is_opt,
                        "false_pruned": False,
                        "rel_gap_pct": rel_gap,
                        "tokens_generated": 0,
                        "nodes_expanded": 1,
                    }
                )
                continue

            prob = HybridNLAllocProblem(inst)
            exact_oracle = HybridNLQuantitativeLPOracle(inst)
            sem_est = make_learned_surrogate(inst, weights)

            if arm == "Feas-CDCL":
                oracle = exact_oracle
                cfg = DualBnCConfig(
                    use_dual_bounds=False, use_feas_cuts=True, use_opt_cuts=False,
                    use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
                    node_selection="dfs", token_budget=budget, beam_width=4,
                )
                proposer: DecisionProposer = MockProposer(noise_std=12.0, tokens_per_call=120, seed=3000 + idx)
            elif arm == "OLP-Proxy (q=0)":
                oracle = ConformalHybridOracle(exact_oracle, sem_est, q_hat=0.0)
                cfg = DualBnCConfig(
                    use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=False,
                    use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
                    node_selection="diving_best_bound", token_budget=budget, beam_width=4,
                )
                proposer = MockProposer(noise_std=12.0, tokens_per_call=120, seed=3000 + idx)
            elif arm == "DualBnC-ExactLP":
                oracle = exact_oracle
                cfg = DualBnCConfig(
                    use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=False,
                    use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
                    node_selection="diving_best_bound", token_budget=budget, beam_width=4,
                )
                proposer = MockProposer(noise_std=12.0, tokens_per_call=120, seed=3000 + idx)
            elif arm == "DualBnC-Conformal (a=0.10)":
                oracle = ConformalHybridOracle(exact_oracle, sem_est, q_hat=q_90)
                cfg = DualBnCConfig(
                    use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=False,
                    use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
                    node_selection="diving_best_bound", token_budget=budget, beam_width=4,
                )
                proposer = MockProposer(noise_std=12.0, tokens_per_call=120, seed=3000 + idx)
            elif arm == "DualBnC-Conformal (a=0.05)":
                oracle = ConformalHybridOracle(exact_oracle, sem_est, q_hat=q_95)
                cfg = DualBnCConfig(
                    use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=False,
                    use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
                    node_selection="diving_best_bound", token_budget=budget, beam_width=4,
                )
                proposer = MockProposer(noise_std=12.0, tokens_per_call=120, seed=3000 + idx)
            else:  # Classical-BnC (Leaf-Rubric, 134-node cap)
                oracle = exact_oracle
                cfg = DualBnCConfig(
                    use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=False,
                    use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
                    node_selection="diving_best_bound", token_budget=budget, max_nodes=134, beam_width=4,
                )
                proposer = PolicyBlindInfraGreedyProposer()

            res = DualBnCEngine(prob, oracle, proposer, cfg).solve()
            is_opt = res.feasible and abs(res.best_cost - z_star) < 1e-5
            is_fp = (not res.stopped_by_budget) and (not is_opt)
            rel_gap = (res.best_cost - z_star) / max(abs(z_star), 1.0) * 100.0 if res.feasible else 100.0
            opts.append(100.0 if is_opt else 0.0)
            gaps.append(rel_gap)
            toks.append(float(res.stats.tokens_generated))
            nodes.append(float(res.stats.nodes_expanded))
            fps.append(100.0 if is_fp else 0.0)
            records.append(
                {
                    "suite": "hybrid_nl_alloc",
                    "budget": budget,
                    "arm": arm,
                    "instance_id": inst.instance_id,
                    "z_star": z_star,
                    "feasible": res.feasible,
                    "optimal": is_opt,
                    "false_pruned": is_fp,
                    "rel_gap_pct": rel_gap,
                    "tokens_generated": res.stats.tokens_generated,
                    "nodes_expanded": res.stats.nodes_expanded,
                }
            )

        per_arm_metrics[arm] = {"opt": opts, "gap": gaps, "tok": toks}
        row = {
            "arm": arm,
            "opt_pct": round(statistics.mean(opts), 2),
            "avg_gap_pct": round(statistics.mean(gaps), 3),
            "avg_toks": round(statistics.mean(toks), 1),
            "avg_nodes": round(statistics.mean(nodes), 1),
            "false_prune_pct": round(statistics.mean(fps), 2),
        }
        summary_rows.append(row)
        print(
            f"{arm:<28} | {row['opt_pct']:5.1f}% | {row['avg_gap_pct']:7.2f}% | "
            f"{row['avg_toks']:8.1f} | {row['avg_nodes']:8.1f} | {row['false_prune_pct']:10.1f}%"
        )

    # 5. Paired bootstrap 95% CIs for key comparisons
    c10 = per_arm_metrics["DualBnC-Conformal (a=0.10)"]
    cis = {}
    for ref in ("Feas-CDCL", "DualBnC-ExactLP", "Classical-BnC (Infra-Only)", "Classical-BnC (Leaf-Rubric)"):
        r = per_arm_metrics[ref]
        cis[f"Conf10_vs_{ref}"] = {
            "delta_opt_ci": list(paired_bootstrap_ci(c10["opt"], r["opt"])),
            "gap_reduction_ci": list(paired_bootstrap_ci(r["gap"], c10["gap"])),
            "tokens_saved_ci": list(paired_bootstrap_ci(r["tok"], c10["tok"])),
        }
        print(f"  CI [Conf10 vs {ref}]: dOpt={cis[f'Conf10_vs_{ref}']['delta_opt_ci']} | GapRed={cis[f'Conf10_vs_{ref}']['gap_reduction_ci']} | TokSaved={cis[f'Conf10_vs_{ref}']['tokens_saved_ci']}")

    out_jsonl = Path("results/suite_d_conformal.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    out_summary = Path("results/suite_d_summary.json")
    out_summary.write_text(
        json.dumps(
            {
                "n_train": n_train,
                "n_cal": n_cal,
                "n_test": n_test,
                "surrogate": "RidgeRegression(l2=2.0, 11 partial-state features)",
                "q_95": round(q_95, 3),
                "q_90": round(q_90, 3),
                "simultaneous_prefix_coverage": cov_summary,
                "arms": summary_rows,
                "paired_bootstrap_cis": cis,
            },
            indent=2,
        )
    )
    print(f"\nSaved {len(records)} records to {out_jsonl} and summary to {out_summary}")


if __name__ == "__main__":
    main()
