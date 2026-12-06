"""Week 5 Multi-Model Live Apple Silicon MLX Evaluation.

Evaluates distinct locally cached model families (e.g., Qwen3.5-9B-4bit and gemma-3-12b-it-4bit)
across 3 verified domains (P-SCO, NATURAL PLAN Trip Planning, Cost-Aware PlanBench) at matched
token budgets, logging exact optimality rate, token usage, cut fathoms, and solver wall-clock %.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src.benchmarks.cost_planbench import (
    BlocksworldHiGHSOracle,
    CostedBlocksworldProblem,
    generate_blocksworld_instance,
)
from src.benchmarks.natural_plan import (
    TripPlanningHiGHSOracle,
    TripPlanningProblem,
    load_natural_plan_trip,
)
from src.benchmarks.p_sco import PSCOProblem, generate_psco_instance
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.llm.mlx_runner import MLXRunner
from src.llm.proposer import MLXDecisionProposer
from src.oracles.lp_highs import PSCOHiGHSOracle


def evaluate_model(
    model_id: str,
    num_instances: int,
    token_budget: int,
    out_path: Path,
) -> None:
    print(
        f"\n================ LIVE MLX MULTI-MODEL EVAL: {model_id} "
        f"(n={num_instances}/domain, B={token_budget} toks) ================",
        flush=True,
    )
    runner = MLXRunner(model_id=model_id, seed=42)
    print(f"Loaded {model_id} in {runner.load_time_s:.2f}s", flush=True)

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
    }

    records: list[dict] = []

    for dom_name, insts in domains.items():
        print(f"\n--- Domain: {dom_name} ---", flush=True)
        beam = 4 if dom_name == "psco_8x4" else (7 if dom_name == "natural_plan_n7" else 10)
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
                use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=True,
                use_linear_benders_cuts=(dom_name == "psco_8x4"),
                use_rc_fixing=(dom_name != "planbench_bw5"),
                use_dominance_cuts=(dom_name != "psco_8x4"),
                use_prompt_cuts=True, node_selection="diving_best_bound", token_budget=token_budget, beam_width=beam,
            ),
        }

        header = (
            f"{'Arm':<16} | {'Feas%':>6} | {'Opt%':>6} | {'AvgGap%':>8} | "
            f"{'AvgToks':>7} | {'AvgNodes':>8} | {'Solver%':>7}"
        )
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
                else:
                    prob = CostedBlocksworldProblem(inst)
                    oracle = BlocksworldHiGHSOracle(inst)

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
                        "rel_gap_pct": (
                            (res.best_cost - z_star) / max(abs(z_star), 1.0) * 100.0
                            if res.feasible
                            else None
                        ),
                        "tokens_generated": res.stats.tokens_generated,
                        "nodes_expanded": res.stats.nodes_expanded,
                        "oracle_time_ms": res.stats.oracle_time_ms,
                        "cut_extract_time_ms": res.stats.cut_extract_time_ms,
                        "llm_time_ms": res.stats.llm_time_ms,
                        "total_time_ms": res.stats.total_time_ms,
                    }
                )

            feas_pct = 100.0 * sum(1 for _, r in arm_res if r.feasible) / len(arm_res)
            opt_pct = (
                100.0
                * sum(1 for z, r in arm_res if r.feasible and abs(r.best_cost - z) < 1e-5)
                / len(arm_res)
            )
            gaps = [
                (r.best_cost - z) / max(abs(z), 1.0) * 100.0 for z, r in arm_res if r.feasible
            ]
            avg_gap = statistics.mean(gaps) if gaps else float("inf")
            avg_toks = statistics.mean(r.stats.tokens_generated for _, r in arm_res)
            avg_nodes = statistics.mean(r.stats.nodes_expanded for _, r in arm_res)
            tot_ms = sum(r.stats.total_time_ms for _, r in arm_res)
            sol_ms = sum(r.stats.oracle_time_ms + r.stats.cut_extract_time_ms for _, r in arm_res)
            sol_pct = 100.0 * sol_ms / tot_ms if tot_ms > 0 else 0.0

            print(
                f"{arm_name:<16} | {feas_pct:5.1f}% | {opt_pct:5.1f}% | {avg_gap:7.2f}% | "
                f"{avg_toks:7.1f} | {avg_nodes:8.1f} | {sol_pct:6.2f}%",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"\nSaved {len(records)} live MLX records to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--num-instances", type=int, default=4)
    parser.add_argument("--budget", type=int, default=700)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    evaluate_model(args.model, args.num_instances, args.budget, Path(args.out))


if __name__ == "__main__":
    main()
