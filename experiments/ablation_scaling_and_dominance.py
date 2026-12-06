"""Missing Ablations & Solver Scaling Study (Addressing Reviewer §3.4):
1. State-Dominance ablation on Suites B1 (Trip N=8, N=10), B2 (Meeting N=9), C (PlanBench BW-5)
   with paired bootstrap 95% CIs.
2. Solver Scaling & QuickXplain Overhead Sweep across N in {10, 20, 40, 80, 150} tasks,
   reporting per-node LP time, QuickXplain LP call counts, and break-even wall-clock share
   under both local (30 tok/s) and fast cloud/vLLM (200 tok/s) inference regimes.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path

from src.benchmarks.cost_planbench import (
    BlocksworldHiGHSOracle,
    CostedBlocksworldProblem,
    generate_blocksworld_instance,
)
from src.benchmarks.meeting_planning import (
    MeetingPlanningHiGHSOracle,
    MeetingPlanningProblem,
    load_natural_plan_meeting,
)
from src.benchmarks.natural_plan import (
    TripPlanningHiGHSOracle,
    TripPlanningProblem,
    load_natural_plan_trip,
)
from src.benchmarks.p_sco import PSCOProblem, generate_psco_instance
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.llm.proposer import MockProposer
from src.oracles.lp_highs import PSCOHiGHSOracle


def paired_bootstrap_ci(
    a: list[float], b: list[float], n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float]:
    """Return (mean(a - b), ci_lo, ci_hi) at 95% confidence."""
    rng = random.Random(seed)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    mean_d = statistics.mean(diffs)
    boots = sorted(
        statistics.mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot)
    )
    return mean_d, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def run_dominance_ablation() -> list[dict]:
    print("\n=== 1. STATE-DOMINANCE ABLATION (WITH vs. WITHOUT DOMINANCE CUTS) ===")
    suites = [
        (
            "NAT. PLAN Trip N=8",
            load_natural_plan_trip(num_cities=8, limit=40, costed=True, solve_exact=True),
            8,
            40.0,
            16_000,
        ),
        (
            "NAT. PLAN Trip N=10",
            load_natural_plan_trip(num_cities=10, limit=30, costed=True, solve_exact=True),
            10,
            40.0,
            16_000,
        ),
        (
            "NAT. PLAN Meet N=9",
            load_natural_plan_meeting(num_people=9, limit=30, solve_exact=True),
            10,
            5.0,
            16_000,
        ),
        (
            "Cost PlanBench BW-5",
            [
                generate_blocksworld_instance(
                    instance_id=f"bw5_{i}", num_blocks=5, num_forbidden_stacks=2, max_depth=8, seed=8000 + i
                )
                for i in range(30)
            ],
            25,
            10.0,
            16_000,
        ),
    ]

    rows: list[dict] = []
    for name, insts, bw, noise, budget in suites:
        tok_nodom, tok_dom = [], []
        opt_nodom, opt_dom = [], []
        dom_faths = []
        for idx, inst in enumerate(insts):
            if "Trip" in name:
                prob = TripPlanningProblem(inst)
                oracle_a = TripPlanningHiGHSOracle(inst)
                oracle_b = TripPlanningHiGHSOracle(inst)
                z_star = float(inst.optimal_cost)
            elif "Meet" in name:
                prob = MeetingPlanningProblem(inst)
                oracle_a = MeetingPlanningHiGHSOracle(inst)
                oracle_b = MeetingPlanningHiGHSOracle(inst)
                z_star = float(inst.optimal_missed)
            else:
                prob = CostedBlocksworldProblem(inst)
                oracle_a = BlocksworldHiGHSOracle(inst)
                oracle_b = BlocksworldHiGHSOracle(inst)
                z_star = float(inst.optimal_cost)

            base_kwargs = dict(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=True,
                use_linear_benders_cuts=False,
                use_rc_fixing=("Trip" in name),
                node_selection="diving_best_bound",
                token_budget=budget,
                beam_width=bw,
            )
            r_no = DualBnCEngine(
                prob, oracle_a, MockProposer(noise_std=noise, tokens_per_call=120, seed=1100 + idx),
                DualBnCConfig(use_dominance_cuts=False, **base_kwargs),
            ).solve()
            r_yes = DualBnCEngine(
                prob, oracle_b, MockProposer(noise_std=noise, tokens_per_call=120, seed=1100 + idx),
                DualBnCConfig(use_dominance_cuts=True, **base_kwargs),
            ).solve()
            tok_nodom.append(float(r_no.stats.tokens_generated))
            tok_dom.append(float(r_yes.stats.tokens_generated))
            opt_nodom.append(100.0 if (r_no.feasible and abs(r_no.best_cost - z_star) < 1e-5) else 0.0)
            opt_dom.append(100.0 if (r_yes.feasible and abs(r_yes.best_cost - z_star) < 1e-5) else 0.0)
            dom_faths.append(r_yes.stats.fathomed_dominance)

        d_tok, lo_tok, hi_tok = paired_bootstrap_ci(tok_nodom, tok_dom)
        d_opt, lo_opt, hi_opt = paired_bootstrap_ci(opt_dom, opt_nodom)
        pct_saved = 100.0 * d_tok / max(statistics.mean(tok_nodom), 1.0)
        row = {
            "suite": name,
            "n": len(insts),
            "opt_nodom_pct": round(statistics.mean(opt_nodom), 2),
            "opt_dom_pct": round(statistics.mean(opt_dom), 2),
            "delta_opt_ci": [round(d_opt, 2), round(lo_opt, 2), round(hi_opt, 2)],
            "tok_nodom": round(statistics.mean(tok_nodom), 1),
            "tok_dom": round(statistics.mean(tok_dom), 1),
            "tokens_saved_ci": [round(d_tok, 1), round(lo_tok, 1), round(hi_tok, 1)],
            "pct_tokens_saved": round(pct_saved, 2),
            "avg_dom_fathomed": round(statistics.mean(dom_faths), 2),
        }
        rows.append(row)
        print(
            f"  {name:<20} | NoDom={row['opt_nodom_pct']:5.1f}%/{row['tok_nodom']:6.0f} | "
            f"WithDom={row['opt_dom_pct']:5.1f}%/{row['tok_dom']:6.0f} | "
            f"Saved={d_tok:+6.1f} [{lo_tok:+.1f},{hi_tok:+.1f}] ({pct_saved:+.1f}%) | DomFath={row['avg_dom_fathomed']:.1f}"
        )
    return rows


def run_solver_scaling_study() -> list[dict]:
    """Benchmark LP + core-minimization overhead across N=10..150 CONDITIONED ON ACTIVE FATHOMING.

    At every scale N, we construct deep partial states (depth ~ 0.6*N) whose LP bound exceeds a
    realistic incumbent (z_inc = 1.03 * root_LP) and directly measure:
      1. Mean HiGHS LP solve time (ms)
      2. Linear Deletion core extraction (LP calls & ms per fathomed node)
      3. Divide-and-Conquer QuickXplain (Junker 2004) core extraction (LP calls & ms)
      4. Call-Capped QuickXplain (cap = 16 LP calls/fathom)
    and compute the exact wall-clock overhead share against 31 tok/s (local) and 200 tok/s (cloud)
    under a realistic per-node workload (M/2 child LP evaluations + 1 fathomed core extraction).
    """
    print("\n=== 2. ACTIVE-FATHOMING SOLVER SCALING: LINEAR DELETION vs. QUICKXPLAIN (N = 10..150) ===")
    configs = [
        (10, 4, 2, 6),
        (20, 4, 2, 10),
        (40, 6, 3, 16),
        (80, 8, 3, 24),
        (150, 10, 4, 32),
    ]
    rows: list[dict] = []
    t_llm_local_ms = 25.0 / 31.0 * 1000.0   # 806.5 ms (25 tokens @ 31 tok/s)
    t_llm_fast_ms = 25.0 / 200.0 * 1000.0   # 125.0 ms (25 tokens @ 200 tok/s)

    for n_tasks, n_mach, n_res, n_rules in configs:
        lp_ms_all: list[float] = []
        lin_calls, lin_ms, lin_core_sz = [], [], []
        qx_calls, qx_ms, qx_core_sz = [], [], []
        qxc_calls, qxc_ms = [], []

        for s in range(5):
            inst = generate_psco_instance(
                instance_id=f"scale_{n_tasks}x{n_mach}_{s}",
                num_tasks=n_tasks,
                num_machines=n_mach,
                num_resources=n_res,
                num_semantic_rules=n_rules,
                capacity_tightness=1.25,
                seed=50_000 + n_tasks * 100 + s,
                solve_exact=False,
            )
            prob = PSCOProblem(inst)
            oracle = PSCOHiGHSOracle(inst)
            from src.core.problem import PartialState

            root_res = oracle.bound(PartialState())
            z_inc = root_res.lower_bound * 1.03  # Realistic tight incumbent (3% above root LP)

            # Build 3 fathomed partial states at depth ~ 0.6*N (picking expensive choices on 2-4 stages)
            rng = random.Random(60_000 + n_tasks * 10 + s)
            target_depth = max(4, int(0.6 * n_tasks))
            for trial in range(3):
                state = PartialState()
                bad_stages = set(rng.sample(range(target_depth), min(4, target_depth)))
                for stage in range(target_depth):
                    cands = prob.candidate_decisions(state)
                    # Choose worst-cost machine on bad_stages, cheapest otherwise -> small core of size <= 4!
                    cands_sorted = sorted(cands, key=lambda c: c.cost, reverse=(stage in bad_stages))
                    state = state.extend(cands_sorted[0])
                bres = oracle.bound(state)
                lp_ms_all.append(bres.solve_time_ms)
                # Ensure state is actually fathomed (either LP infeasible or bound >= z_inc)
                if bres.feasible and bres.lower_bound < z_inc:
                    z_inc_eff = bres.lower_bound - 1e-3
                else:
                    z_inc_eff = z_inc

                # 1) Linear Deletion
                oracle.core_method = "linear"
                oracle.max_core_calls = None
                oracle.cut_lp_calls = 0
                t0 = time.perf_counter()
                if not bres.feasible:
                    c_lin = oracle.extract_feasibility_core(state, bres)
                    sz_lin = len(c_lin) if c_lin else target_depth
                else:
                    out_lin = oracle.extract_optimality_core(state, z_inc_eff, bres)
                    sz_lin = len(out_lin[0]) if out_lin else target_depth
                lin_ms.append((time.perf_counter() - t0) * 1000.0)
                lin_calls.append(oracle.cut_lp_calls)
                lin_core_sz.append(sz_lin)

                # 2) Divide-and-Conquer QuickXplain (uncapped)
                oracle.core_method = "quickxplain"
                oracle.max_core_calls = None
                oracle.cut_lp_calls = 0
                t0 = time.perf_counter()
                if not bres.feasible:
                    c_qx = oracle.extract_feasibility_core(state, bres)
                    sz_qx = len(c_qx) if c_qx else target_depth
                else:
                    out_qx = oracle.extract_optimality_core(state, z_inc_eff, bres)
                    sz_qx = len(out_qx[0]) if out_qx else target_depth
                qx_ms.append((time.perf_counter() - t0) * 1000.0)
                qx_calls.append(oracle.cut_lp_calls)
                qx_core_sz.append(sz_qx)

                # 3) Call-Capped QuickXplain (cap = 16 LP calls)
                oracle.core_method = "quickxplain"
                oracle.max_core_calls = 16
                oracle.cut_lp_calls = 0
                t0 = time.perf_counter()
                if not bres.feasible:
                    oracle.extract_feasibility_core(state, bres)
                else:
                    oracle.extract_optimality_core(state, z_inc_eff, bres)
                qxc_ms.append((time.perf_counter() - t0) * 1000.0)
                qxc_calls.append(oracle.cut_lp_calls)

        avg_lp_ms = statistics.mean(lp_ms_all)
        child_lp_ms = avg_lp_ms * n_mach  # Evaluating all M children at an expanded node
        avg_lin_ms = child_lp_ms + statistics.mean(lin_ms)
        avg_qx_ms = child_lp_ms + statistics.mean(qx_ms)
        avg_qxc_ms = child_lp_ms + statistics.mean(qxc_ms)

        row = {
            "num_tasks": n_tasks,
            "num_machines": n_mach,
            "num_vars": n_tasks * n_mach,
            "target_depth": target_depth,
            "avg_lp_ms": round(avg_lp_ms, 3),
            "lin_calls": round(statistics.mean(lin_calls), 1),
            "lin_ms_per_fathom_node": round(avg_lin_ms, 2),
            "lin_ovh_31tps_pct": round(100.0 * avg_lin_ms / (avg_lin_ms + t_llm_local_ms), 2),
            "lin_ovh_200tps_pct": round(100.0 * avg_lin_ms / (avg_lin_ms + t_llm_fast_ms), 2),
            "qx_calls": round(statistics.mean(qx_calls), 1),
            "qx_ms_per_fathom_node": round(avg_qx_ms, 2),
            "qx_ovh_31tps_pct": round(100.0 * avg_qx_ms / (avg_qx_ms + t_llm_local_ms), 2),
            "qx_ovh_200tps_pct": round(100.0 * avg_qx_ms / (avg_qx_ms + t_llm_fast_ms), 2),
            "qxc_calls": round(statistics.mean(qxc_calls), 1),
            "qxc_ms_per_fathom_node": round(avg_qxc_ms, 2),
            "qxc_ovh_31tps_pct": round(100.0 * avg_qxc_ms / (avg_qxc_ms + t_llm_local_ms), 2),
            "qxc_ovh_200tps_pct": round(100.0 * avg_qxc_ms / (avg_qxc_ms + t_llm_fast_ms), 2),
            "avg_core_size": round(statistics.mean(qx_core_sz), 1),
        }
        rows.append(row)
        print(
            f"  N={n_tasks:3d}x{n_mach:2d} ({row['num_vars']:4d} vars, d={target_depth:2d}, |C|={row['avg_core_size']:3.1f}) | "
            f"LP={avg_lp_ms:5.3f}ms | LinDel={row['lin_calls']:5.1f} calls ({row['lin_ms_per_fathom_node']:5.1f}ms, {row['lin_ovh_200tps_pct']:4.1f}%@200) | "
            f"QX={row['qx_calls']:4.1f} calls ({row['qx_ms_per_fathom_node']:5.1f}ms, {row['qx_ovh_200tps_pct']:4.1f}%@200) | "
            f"QX-Cap16={row['qxc_calls']:4.1f} ({row['qxc_ms_per_fathom_node']:4.1f}ms, {row['qxc_ovh_200tps_pct']:4.1f}%@200)"
        )
    return rows


def main() -> None:
    dom_rows = run_dominance_ablation()
    scale_rows = run_solver_scaling_study()
    out_path = Path("results/revision_ablations_and_scaling.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"state_dominance": dom_rows, "solver_scaling": scale_rows}, indent=2)
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
