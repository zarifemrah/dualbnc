"""Scaled Live Apple Silicon MLX Evaluation Suite (Addressing Reviewer §3.1, §3.2, §3.4).

Evaluates real local LLMs (Qwen3.5-9B-4bit, gemma-3-12b-it-4bit) with:
  1. Scaled sample sizes (n >= 16-20 instances/domain) across 4 domains:
     - P-SCO (8x4)
     - NATURAL PLAN Trip (N=7)
     - Cost-Aware PlanBench (BW-5, fixed complete beam_width=25!)
     - Suite D HybridNLAlloc (6x4, end-to-end ConformalHybridOracle)
  2. Real-LLM Prompt Cut Injection ablation (DualBnC-Full vs. DualBnC-NoPromptCuts).
  3. Fair Iterative Self-Debugging Text-to-MILP baseline (R=3 rounds, B=4500 tokens).
  4. Instance-Prefix KV-Cache prefill latency benchmark.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from src.baselines.text_to_milp import run_iterative_text_to_milp
from src.benchmarks.cost_planbench import (
    BlocksworldHiGHSOracle,
    CostedBlocksworldProblem,
    generate_blocksworld_instance,
)
from src.benchmarks.hybrid_nl_alloc import (
    HybridNLAllocProblem,
    HybridNLQuantitativeLPOracle,
    generate_hybrid_nl_instance,
    make_surrogate_semantic_estimator,
)
from src.benchmarks.natural_plan import (
    TripPlanningHiGHSOracle,
    TripPlanningProblem,
    load_natural_plan_trip,
)
from src.benchmarks.p_sco import PSCOProblem, generate_psco_instance
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.core.problem import PartialState
from src.llm.mlx_runner import MLXRunner
from src.llm.proposer import MLXDecisionProposer
from src.oracles.conformal import ConformalHybridOracle, calibrate_conformal_quantile
from src.oracles.lp_highs import PSCOHiGHSOracle


def calibrate_suite_d_qhat(num_workloads: int = 6, n_cal: int = 60, alpha: float = 0.05) -> float:
    cal_scores: list[float] = []
    for i in range(n_cal):
        inst = generate_hybrid_nl_instance(f"mlx_d_cal_{i}", num_workloads=num_workloads, seed=40_000 + i)
        prob = HybridNLAllocProblem(inst)
        sem_est = make_surrogate_semantic_estimator(inst, noise_std=8.0, seed=777)
        assert inst.optimal_assignment is not None
        state = PartialState()
        max_over = -float("inf")
        for d, c in enumerate(inst.optimal_assignment):
            max_over = max(max_over, sem_est(state) - inst.optimal_sem_remaining[d])
            cands = {x.decision_id: x for x in prob.candidate_decisions(state)}
            state = state.extend(cands[f"w{d}=c{c}"])
        max_over = max(max_over, sem_est(state) - inst.optimal_sem_remaining[num_workloads])
        cal_scores.append(max_over)
    return calibrate_conformal_quantile(cal_scores, alpha=alpha)


def benchmark_kv_cache(runner: MLXRunner, instances: list) -> dict:
    """Measure prefill latency with vs. without instance-level prefix KV-cache reuse."""
    cached_prefill_ms, uncached_prefill_ms = [], []
    for inst in instances[:4]:
        prob = PSCOProblem(inst)
        prefix = (
            "You are an expert combinatorial optimization reasoning agent.\n"
            f"PROBLEM:\n{prob.describe_problem()}\n\n"
        )
        suffix = "CURRENT SEARCH NODE:\nStage 0: choose best host for t0 from [t0=m0, t0=m1, t0=m2, t0=m3].\n["
        runner.clear_prefix_cache()
        runner.prefill_prefix("kv_bench", prefix, lower_bound=0.0)
        # 3 cached calls
        for _ in range(3):
            st = runner.generate_from_prefix("kv_bench", suffix, max_tokens=16, temp=0.0, stop_strings=("]",))
            cached_prefill_ms.append(st.prefill_ms)
        # 3 uncached calls
        for _ in range(3):
            st = runner.generate_from_prefix(None, prefix + suffix, max_tokens=16, temp=0.0, stop_strings=("]",))
            uncached_prefill_ms.append(st.prefill_ms)

    avg_cached = statistics.mean(cached_prefill_ms)
    avg_uncached = statistics.mean(uncached_prefill_ms)
    speedup = avg_uncached / max(avg_cached, 1e-6)
    res = {
        "model": runner.model_id,
        "avg_cached_prefill_ms": round(avg_cached, 2),
        "avg_uncached_prefill_ms": round(avg_uncached, 2),
        "prefill_speedup_x": round(speedup, 2),
    }
    print(
        f"\n[KV-Cache Benchmark] Uncached prefill={avg_uncached:.1f}ms vs. "
        f"Cached={avg_cached:.1f}ms ({speedup:.2f}x speedup)",
        flush=True,
    )
    return res


def run_iterative_t2m_eval(runner: MLXRunner, psco_insts: list, suite_d_insts: list, n_eval: int = 8) -> list[dict]:
    """Evaluate fair OptiMUS-style Iterative Self-Debugging Text-to-MILP (R=3, B=4500)."""
    print(f"\n=== ITERATIVE TEXT-TO-MILP (R=3, B=4500 toks, n={n_eval}/domain) ===", flush=True)
    rows: list[dict] = []
    for dom, insts in (("psco_8x4", psco_insts[:n_eval]), ("suite_d_6x4", suite_d_insts[:n_eval])):
        feas_cnt, opt_cnt, toks_list, rounds_list = 0, 0, [], []
        for inst in insts:
            prob = PSCOProblem(inst) if dom == "psco_8x4" else HybridNLAllocProblem(inst)
            z_star = float(inst.optimal_cost)
            res, diag = run_iterative_text_to_milp(
                prob, runner, max_rounds=3, max_tokens_per_round=1500, total_token_budget=4500, timeout_s=8.0
            )
            is_opt = res.feasible and abs(res.best_cost - z_star) < 1e-5
            feas_cnt += int(res.feasible)
            opt_cnt += int(is_opt)
            toks_list.append(res.stats.tokens_generated)
            rounds_list.append(diag.rounds_used)
            rows.append(
                {
                    "model": runner.model_id,
                    "domain": dom,
                    "instance_id": inst.instance_id,
                    "z_star": z_star,
                    "feasible": res.feasible,
                    "optimal": is_opt,
                    "best_cost": res.best_cost if res.feasible else None,
                    "rounds_used": diag.rounds_used,
                    "tokens_generated": res.stats.tokens_generated,
                    "error_summary": diag.error_summary[:160],
                }
            )
        print(
            f"  {dom:<14} | Feas={100*feas_cnt/n_eval:5.1f}% | Opt={100*opt_cnt/n_eval:5.1f}% | "
            f"AvgToks={statistics.mean(toks_list):6.0f} | AvgRounds={statistics.mean(rounds_list):.2f}",
            flush=True,
        )
    return rows


def evaluate_model(
    model_id: str,
    num_instances: int,
    token_budget: int,
    out_path: Path,
    run_extras: bool = False,
) -> None:
    t_start = time.perf_counter()
    print(
        f"\n================ SCALED LIVE MLX EVAL: {model_id} "
        f"(n={num_instances}/domain, B={token_budget} toks) ================",
        flush=True,
    )
    runner = MLXRunner(model_id=model_id, seed=42)
    print(f"Loaded {model_id} in {runner.load_time_s:.2f}s", flush=True)

    q_hat_d = calibrate_suite_d_qhat(num_workloads=6, n_cal=60, alpha=0.05)
    print(f"Suite D calibrated q_0.95 = {q_hat_d:.2f}", flush=True)

    domains = {
        "psco_8x4": [
            generate_psco_instance(
                instance_id=f"mlx_psco_{i}",
                num_tasks=8,
                num_machines=4,
                num_resources=2,
                num_semantic_rules=6,
                capacity_tightness=1.20,
                seed=3100 + i,
            )
            for i in range(num_instances)
        ],
        "natural_plan_n7": load_natural_plan_trip(
            num_cities=7, limit=num_instances, costed=True, solve_exact=True
        ),
        "planbench_bw5": [
            generate_blocksworld_instance(
                instance_id=f"mlx_bw5_{i}",
                num_blocks=5,
                num_forbidden_stacks=2,
                max_depth=8,
                seed=8100 + i,
            )
            for i in range(num_instances)
        ],
        "suite_d_6x4": [
            generate_hybrid_nl_instance(
                instance_id=f"mlx_sd_{i}",
                num_workloads=6,
                capacity_tightness=1.25,
                seed=45_000 + i,
            )
            for i in range(num_instances)
        ],
    }

    records: list[dict] = []
    for dom_name, insts in domains.items():
        print(f"\n--- Domain: {dom_name} (n={len(insts)}) ---", flush=True)
        beam = 4 if dom_name in ("psco_8x4", "suite_d_6x4") else (7 if dom_name == "natural_plan_n7" else 25)
        arms = {
            "Feas-CDCL": DualBnCConfig(
                use_dual_bounds=False, use_feas_cuts=True, use_opt_cuts=False,
                use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
                use_prompt_cuts=True, node_selection="dfs", token_budget=token_budget, beam_width=beam,
            ),
            "DualBnC-Bounds": DualBnCConfig(
                use_dual_bounds=True, use_feas_cuts=False, use_opt_cuts=False,
                use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
                use_prompt_cuts=False, node_selection="diving_best_bound", token_budget=token_budget, beam_width=beam,
            ),
            "DualBnC-Full": DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=(dom_name != "suite_d_6x4"),
                use_linear_benders_cuts=(dom_name == "psco_8x4"),
                use_rc_fixing=(dom_name in ("psco_8x4", "natural_plan_n7")),
                use_dominance_cuts=(dom_name in ("natural_plan_n7", "planbench_bw5")),
                use_prompt_cuts=True,
                node_selection="diving_best_bound",
                token_budget=token_budget,
                beam_width=beam,
            ),
        }
        # Include Prompt-Cut Injection ablation on P-SCO (where Type I/II cuts fire heavily)
        if dom_name == "psco_8x4":
            arms["DualBnC-NoPromptCuts"] = DualBnCConfig(
                use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=True,
                use_linear_benders_cuts=True, use_rc_fixing=True, use_dominance_cuts=False,
                use_prompt_cuts=False, node_selection="diving_best_bound", token_budget=token_budget, beam_width=beam,
            )

        header = f"{'Arm':<20} | {'Feas%':>6} | {'Opt%':>6} | {'AvgGap%':>8} | {'AvgToks':>7} | {'AvgNodes':>8} | {'Solver%':>7}"
        print(header, flush=True)
        print("-" * len(header), flush=True)

        for arm_name, cfg in arms.items():
            arm_res = []
            for inst in insts:
                if dom_name == "psco_8x4":
                    prob = PSCOProblem(inst)
                    oracle = PSCOHiGHSOracle(inst)
                elif dom_name == "natural_plan_n7":
                    prob = TripPlanningProblem(inst)
                    oracle = TripPlanningHiGHSOracle(inst)
                elif dom_name == "planbench_bw5":
                    prob = CostedBlocksworldProblem(inst)
                    oracle = BlocksworldHiGHSOracle(inst)
                else:
                    prob = HybridNLAllocProblem(inst)
                    exact_o = HybridNLQuantitativeLPOracle(inst)
                    sem_est = make_surrogate_semantic_estimator(inst, noise_std=8.0, seed=777)
                    oracle = (
                        ConformalHybridOracle(exact_o, sem_est, q_hat=q_hat_d)
                        if arm_name == "DualBnC-Full"
                        else exact_o
                    )

                z_star = float(inst.optimal_cost)
                proposer = MLXDecisionProposer(runner, max_tokens=48, temp=0.0)
                res = DualBnCEngine(prob, oracle, proposer, cfg).solve()
                arm_res.append((z_star, res))
                records.append(
                    {
                        "model": model_id,
                        "domain": dom_name,
                        "arm": arm_name,
                        "instance_id": inst.instance_id,
                        "z_star": z_star,
                        "feasible": res.feasible,
                        "optimal": res.feasible and abs(res.best_cost - z_star) < 1e-5,
                        "certified_optimal": res.certified_optimal,
                        "branching_truncated": res.branching_truncated,
                        "rel_gap_pct": (res.best_cost - z_star) / max(abs(z_star), 1.0) * 100.0 if res.feasible else None,
                        "tokens_generated": res.stats.tokens_generated,
                        "nodes_expanded": res.stats.nodes_expanded,
                        "fathomed_semantic_infeas": res.stats.fathomed_semantic_infeas,
                        "oracle_time_ms": res.stats.oracle_time_ms,
                        "cut_extract_time_ms": res.stats.cut_extract_time_ms,
                        "llm_time_ms": res.stats.llm_time_ms,
                        "total_time_ms": res.stats.total_time_ms,
                    }
                )

            feas_pct = 100.0 * sum(1 for _, r in arm_res if r.feasible) / len(arm_res)
            opt_pct = 100.0 * sum(1 for z, r in arm_res if r.feasible and abs(r.best_cost - z) < 1e-5) / len(arm_res)
            gaps = [(r.best_cost - z) / max(abs(z), 1.0) * 100.0 for z, r in arm_res if r.feasible]
            avg_gap = statistics.mean(gaps) if gaps else float("inf")
            avg_toks = statistics.mean(r.stats.tokens_generated for _, r in arm_res)
            avg_nodes = statistics.mean(r.stats.nodes_expanded for _, r in arm_res)
            tot_solver = sum(r.stats.oracle_time_ms + r.stats.cut_extract_time_ms for _, r in arm_res)
            tot_wall = sum(r.stats.total_time_ms for _, r in arm_res)
            solver_pct = 100.0 * tot_solver / max(tot_wall, 1e-6)
            print(
                f"{arm_name:<20} | {feas_pct:5.1f}% | {opt_pct:5.1f}% | {avg_gap:7.2f}% | "
                f"{avg_toks:7.1f} | {avg_nodes:8.1f} | {solver_pct:6.2f}%",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"\nSaved {len(records)} records to {out_path} in {(time.perf_counter()-t_start)/60:.1f} min", flush=True)

    if run_extras:
        kv_res = benchmark_kv_cache(runner, domains["psco_8x4"])
        t2m_rows = run_iterative_t2m_eval(runner, domains["psco_8x4"], domains["suite_d_6x4"], n_eval=min(10, num_instances))
        extra_path = out_path.with_name(out_path.stem + "_extras.json")
        extra_path.write_text(json.dumps({"kv_cache": kv_res, "iterative_text_to_milp": t2m_rows}, indent=2))
        print(f"Saved extras to {extra_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--num-instances", type=int, default=16)
    parser.add_argument("--budget", type=int, default=800)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--extras", action="store_true")
    args = parser.parse_args()
    evaluate_model(args.model, args.num_instances, args.budget, Path(args.out), run_extras=args.extras)


if __name__ == "__main__":
    main()
