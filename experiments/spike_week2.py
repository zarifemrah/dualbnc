"""Week 2 Decisive Kill-or-Proceed Feasibility Spike Runner.

Runs matched-budget Pareto sweeps across B in {4k, 8k, 16k, 32k} on:
  - Task 1: P-SCO (10x4, 40 instances)
  - Task 2: Official NATURAL PLAN Trip Planning (N=8 cities, 40 instances, costed)

Also supports `--text-to-milp` live MLX diagnostic check on Qwen3.5-9B-4bit.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from src.baselines.cot_bon import run_best_of_n
from src.baselines.text_to_milp import run_text_to_milp
from src.benchmarks.natural_plan import (
    TripPlanningHiGHSOracle,
    TripPlanningInstance,
    TripPlanningProblem,
    load_natural_plan_trip,
)
from src.benchmarks.p_sco import PSCOInstance, PSCOProblem, generate_psco_instance
from src.core.engine import DualBnCConfig, DualBnCEngine, SearchResult
from src.core.problem import PartialState, SemanticCombinatorialProblem
from src.llm.proposer import ClassicalGreedyProposer, ClassicalRandomProposer, MockProposer
from src.oracles.base import BoundResult, DualOracle
from src.oracles.lp_highs import PSCOHiGHSOracle


class PSCOOLPProxyOracle(DualOracle):
    """Heuristic/PRM-style lower bound proxy for P-SCO (no LP dual, no cuts)."""

    def __init__(self, instance: PSCOInstance, noise_std: float = 12.0, seed: int = 42) -> None:
        self.min_task_cost = [min(row) for row in instance.costs]
        self.noise_std = noise_std
        self.rng = random.Random(seed)

    def bound(self, state: PartialState) -> BoundResult:
        rem = sum(self.min_task_cost[state.depth :])
        est = max(state.prefix_cost, state.prefix_cost + rem + self.rng.gauss(0.0, self.noise_std))
        return BoundResult(feasible=True, lower_bound=est, solve_time_ms=0.01)


class TripOLPProxyOracle(DualOracle):
    """Heuristic/PRM-style lower bound proxy for Trip Planning (no LP dual, no cuts)."""

    def __init__(self, instance: TripPlanningInstance, noise_std: float = 45.0, seed: int = 42) -> None:
        self.avg_edge = (
            statistics.mean(instance.flight_costs.values()) if instance.flight_costs else 0.0
        )
        self.n = len(instance.cities)
        self.noise_std = noise_std
        self.rng = random.Random(seed)

    def bound(self, state: PartialState) -> BoundResult:
        rem_legs = max(0, self.n - state.depth - (0 if state.depth > 0 else 1))
        est = max(
            state.prefix_cost,
            state.prefix_cost + rem_legs * self.avg_edge * 0.75 + self.rng.gauss(0.0, self.noise_std),
        )
        return BoundResult(feasible=True, lower_bound=est, solve_time_ms=0.01)


def run_benchmark_sweep(
    task: str,
    budgets: list[int],
    num_instances: int,
    out_path: Path,
) -> list[dict]:
    """Run all 7 arms across all budgets for `task` ('psco' or 'natural_plan')."""
    print(f"\n================ WEEK 2 SPIKE: {task.upper()} ({num_instances} instances) ================")

    if task == "psco":
        raw_instances = [
            generate_psco_instance(
                instance_id=f"psco_10x4_{i}",
                num_tasks=10,
                num_machines=4,
                num_resources=2,
                num_semantic_rules=8,
                capacity_tightness=1.20,
                seed=4000 + i,
            )
            for i in range(num_instances)
        ]
        beam_width = 4
        noise_std = 10.0
    else:
        raw_instances = load_natural_plan_trip(
            num_cities=8, limit=num_instances, costed=True, solve_exact=True
        )
        beam_width = 8
        noise_std = 40.0

    records: list[dict] = []

    for budget in budgets:
        print(f"\n--- Budget B = {budget} tokens ---")
        header = (
            f"{'Arm':<18} | {'Feas%':>6} | {'Opt%':>6} | {'AvgGap%':>8} | "
            f"{'AvgToks':>8} | {'AvgNodes':>8} | {'BoundFath':>9} | {'CutFath':>8}"
        )
        print(header)
        print("-" * len(header))

        arm_names = [
            "Best-of-N",
            "ToT-DFS",
            "OLP-Proxy",
            "Feas-CDCL",
            "DualBnC-Bounds",
            "DualBnC-Full",
            "Classical-BnC-Greedy",
            "Classical-BnC-Random",
        ]

        for arm in arm_names:
            arm_res: list[tuple[float, SearchResult]] = []
            for idx, inst in enumerate(raw_instances):
                z_star = inst.optimal_cost
                assert z_star is not None
                prob: SemanticCombinatorialProblem = (
                    PSCOProblem(inst) if task == "psco" else TripPlanningProblem(inst)
                )
                if arm == "Classical-BnC-Greedy":
                    proposer = ClassicalGreedyProposer()
                elif arm == "Classical-BnC-Random":
                    proposer = ClassicalRandomProposer(seed=900 + idx)
                else:
                    proposer = MockProposer(noise_std=noise_std, tokens_per_call=120, seed=900 + idx)

                if arm == "Best-of-N":
                    res = run_best_of_n(prob, proposer, token_budget=budget)
                else:
                    if arm == "OLP-Proxy":
                        oracle: DualOracle = (
                            PSCOOLPProxyOracle(inst, seed=600 + idx)
                            if task == "psco"
                            else TripOLPProxyOracle(inst, seed=600 + idx)
                        )
                        cfg = DualBnCConfig(
                            use_dual_bounds=True,
                            use_feas_cuts=False,
                            use_opt_cuts=False,
                            use_linear_benders_cuts=False,
                            use_rc_fixing=False,
                            use_prompt_cuts=False,
                            node_selection="diving_best_bound",
                            token_budget=budget,
                            beam_width=beam_width,
                        )
                    else:
                        oracle = (
                            PSCOHiGHSOracle(inst)
                            if task == "psco"
                            else TripPlanningHiGHSOracle(inst)
                        )
                        if arm == "ToT-DFS":
                            cfg = DualBnCConfig(
                                use_dual_bounds=False,
                                use_feas_cuts=False,
                                use_opt_cuts=False,
                                use_linear_benders_cuts=False,
                                use_rc_fixing=False,
                                use_prompt_cuts=False,
                                node_selection="dfs",
                                token_budget=budget,
                                beam_width=beam_width,
                            )
                        elif arm == "Feas-CDCL":
                            cfg = DualBnCConfig(
                                use_dual_bounds=False,
                                use_feas_cuts=True,
                                use_opt_cuts=False,
                                use_linear_benders_cuts=False,
                                use_rc_fixing=False,
                                use_prompt_cuts=True,
                                node_selection="dfs",
                                token_budget=budget,
                                beam_width=beam_width,
                            )
                        elif arm == "DualBnC-Bounds":
                            cfg = DualBnCConfig(
                                use_dual_bounds=True,
                                use_feas_cuts=False,
                                use_opt_cuts=False,
                                use_linear_benders_cuts=False,
                                use_rc_fixing=False,
                                use_prompt_cuts=False,
                                node_selection="diving_best_bound",
                                token_budget=budget,
                                beam_width=beam_width,
                            )
                        else:  # DualBnC-Full
                            cfg = DualBnCConfig(
                                use_dual_bounds=True,
                                use_feas_cuts=True,
                                use_opt_cuts=True,
                                use_linear_benders_cuts=(task == "psco"),
                                use_rc_fixing=True,
                                use_prompt_cuts=True,
                                node_selection="diving_best_bound",
                                token_budget=budget,
                                beam_width=beam_width,
                            )
                    res = DualBnCEngine(prob, oracle, proposer, cfg).solve()

                arm_res.append((z_star, res))
                rel_gap = (res.best_cost - z_star) / z_star * 100.0 if res.feasible else None
                records.append(
                    {
                        "task": task,
                        "budget": budget,
                        "arm": arm,
                        "instance_id": inst.instance_id,
                        "z_star": z_star,
                        "feasible": res.feasible,
                        "optimal": res.feasible and abs(res.best_cost - z_star) < 1e-5,
                        "rel_gap_pct": rel_gap,
                        "tokens_generated": res.stats.tokens_generated,
                        "nodes_expanded": res.stats.nodes_expanded,
                        "fathomed_dual_bound": res.stats.fathomed_dual_bound,
                        "fathomed_feas_cut": res.stats.fathomed_feas_cut,
                        "fathomed_opt_cut": res.stats.fathomed_opt_cut,
                        "fathomed_benders_cut": res.stats.fathomed_benders_cut,
                        "fathomed_rc_fixed": res.stats.fathomed_rc_fixed,
                    }
                )

            feas_pct = 100.0 * sum(1 for _, r in arm_res if r.feasible) / len(arm_res)
            opt_pct = (
                100.0
                * sum(1 for z, r in arm_res if r.feasible and abs(r.best_cost - z) < 1e-5)
                / len(arm_res)
            )
            gaps = [(r.best_cost - z) / z * 100.0 for z, r in arm_res if r.feasible]
            avg_gap = statistics.mean(gaps) if gaps else float("inf")
            avg_toks = statistics.mean(r.stats.tokens_generated for _, r in arm_res)
            avg_nodes = statistics.mean(r.stats.nodes_expanded for _, r in arm_res)
            avg_bf = statistics.mean(r.stats.fathomed_dual_bound for _, r in arm_res)
            avg_cf = statistics.mean(
                r.stats.fathomed_feas_cut
                + r.stats.fathomed_opt_cut
                + r.stats.fathomed_benders_cut
                + r.stats.fathomed_rc_fixed
                for _, r in arm_res
            )
            print(
                f"{arm:<18} | {feas_pct:5.1f}% | {opt_pct:5.1f}% | {avg_gap:7.2f}% | "
                f"{avg_toks:8.1f} | {avg_nodes:8.1f} | {avg_bf:9.1f} | {avg_cf:8.1f}",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"\nSaved {len(records)} records to {out_path}")
    return records


def run_text_to_milp_diagnostic(model_id: str, num_instances: int) -> None:
    """Live Qwen3.5-9B-4bit diagnostic for One-Shot Text-to-MILP on P-SCO and Natural Plan."""
    from src.llm.mlx_runner import MLXRunner

    runner = MLXRunner(model_id=model_id, seed=42)
    print(f"\n=== One-Shot Text-to-MILP Diagnostic ({model_id}, {num_instances} instances each) ===")

    for task in ("psco", "natural_plan"):
        if task == "psco":
            insts = [
                generate_psco_instance(
                    instance_id=f"t2m_psco_{i}",
                    num_tasks=8,
                    num_machines=4,
                    num_resources=2,
                    num_semantic_rules=6,
                    capacity_tightness=1.20,
                    seed=5000 + i,
                )
                for i in range(num_instances)
            ]
        else:
            insts = load_natural_plan_trip(
                num_cities=8, limit=num_instances, costed=True, solve_exact=True
            )

        feas_cnt = 0
        opt_cnt = 0
        exec_cnt = 0
        errors: list[str] = []
        toks: list[int] = []

        for inst in insts:
            prob: SemanticCombinatorialProblem = (
                PSCOProblem(inst) if task == "psco" else TripPlanningProblem(inst)
            )
            res, diag = run_text_to_milp(prob, runner, max_tokens=1000, timeout_s=8.0)
            toks.append(res.stats.tokens_generated)
            if diag.exec_succeeded:
                exec_cnt += 1
            if res.feasible:
                feas_cnt += 1
                assert inst.optimal_cost is not None
                if abs(res.best_cost - inst.optimal_cost) < 1e-5:
                    opt_cnt += 1
            else:
                errors.append(diag.error_summary)

        print(
            f"[{task:<12}] ExecOK={100*exec_cnt/num_instances:5.1f}% | "
            f"Feas={100*feas_cnt/num_instances:5.1f}% | "
            f"Opt={100*opt_cnt/num_instances:5.1f}% | "
            f"AvgToks={statistics.mean(toks):.0f} | SampleErrors={errors[:3]}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, default="psco,natural_plan")
    parser.add_argument("--budgets", type=str, default="4000,8000,16000,32000")
    parser.add_argument("--num-instances", type=int, default=40)
    parser.add_argument("--text-to-milp", action="store_true")
    parser.add_argument("--t2m-instances", type=int, default=6)
    parser.add_argument("--model", type=str, default="mlx-community/Qwen3.5-9B-4bit")
    args = parser.parse_args()

    if args.text_to_milp:
        run_text_to_milp_diagnostic(args.model, args.t2m_instances)
        return

    budgets = [int(x) for x in args.budgets.split(",")]
    for task in args.tasks.split(","):
        run_benchmark_sweep(
            task=task.strip(),
            budgets=budgets,
            num_instances=args.num_instances,
            out_path=Path(f"results/spike_week2_{task.strip()}.jsonl"),
        )


if __name__ == "__main__":
    main()
