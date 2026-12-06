"""Week 1 Feasibility Spike: Controlled & Live-MLX Evaluation of DualBnC vs. Baselines.

Usage:
  # Fast algorithmic sweep (40 instances of P-SCO 10x4, MockProposer, sandbox-safe):
  .venv/bin/python experiments/spike_week1.py --mode mock --num-instances 40 --budget 16000

  # Live Apple Silicon MLX sweep (Qwen3.5-9B-4bit on Metal GPU):
  .venv/bin/python experiments/spike_week1.py --mode mlx --num-instances 8 --budget 4000
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from src.benchmarks.p_sco import PSCOInstance, PSCOProblem, generate_psco_instance
from src.core.engine import DualBnCConfig, DualBnCEngine, SearchResult
from src.core.problem import PartialState
from src.llm.proposer import DecisionProposer, MockProposer
from src.oracles.base import BoundResult, DualOracle
from src.oracles.lp_highs import PSCOHiGHSOracle


class OLPProxyOracle(DualOracle):
    """Proxy for Optimizable LLM Planning (OLP): heuristic/PRM-estimated lower bound.

    Uses greedy per-task minimum cost + Gaussian estimation noise (no LP relaxation,
    no exact admissibility guarantee, no cuts). Can occasionally over-estimate and
    falsely prune the true optimum, or under-estimate and fail to prune suboptimal subtrees.
    """

    def __init__(self, instance: PSCOInstance, noise_std: float = 12.0, seed: int = 42) -> None:
        self.instance = instance
        self.noise_std = noise_std
        self.rng = random.Random(seed)
        self.min_task_cost = [min(row) for row in instance.costs]

    def bound(self, state: PartialState) -> BoundResult:
        rem = sum(self.min_task_cost[state.depth :])
        noise = self.rng.gauss(0.0, self.noise_std)
        est = max(state.prefix_cost, state.prefix_cost + rem + noise)
        return BoundResult(feasible=True, lower_bound=est, solve_time_ms=0.01)


def make_arms(token_budget: int, beam_width: int) -> dict[str, tuple[str, DualBnCConfig]]:
    """Return (oracle_kind, DualBnCConfig) for every experimental arm."""
    return {
        "ToT-DFS": (
            "lp",
            DualBnCConfig(
                use_dual_bounds=False,
                use_feas_cuts=False,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_prompt_cuts=False,
                node_selection="dfs",
                token_budget=token_budget,
                beam_width=beam_width,
            ),
        ),
        "OLP-Proxy": (
            "olp",
            DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=False,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_prompt_cuts=False,
                node_selection="diving_best_bound",
                token_budget=token_budget,
                beam_width=beam_width,
            ),
        ),
        "Feas-CDCL": (
            "lp",
            DualBnCConfig(
                use_dual_bounds=False,
                use_feas_cuts=True,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_prompt_cuts=True,
                node_selection="dfs",
                token_budget=token_budget,
                beam_width=beam_width,
            ),
        ),
        "DualBnC-Bounds": (
            "lp",
            DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=False,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_prompt_cuts=False,
                node_selection="diving_best_bound",
                token_budget=token_budget,
                beam_width=beam_width,
            ),
        ),
        "DualBnC-FeasCuts": (
            "lp",
            DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=False,
                use_linear_benders_cuts=False,
                use_rc_fixing=False,
                use_prompt_cuts=True,
                node_selection="diving_best_bound",
                token_budget=token_budget,
                beam_width=beam_width,
            ),
        ),
        "DualBnC-Full": (
            "lp",
            DualBnCConfig(
                use_dual_bounds=True,
                use_feas_cuts=True,
                use_opt_cuts=True,
                use_linear_benders_cuts=True,
                use_rc_fixing=True,
                use_prompt_cuts=True,
                node_selection="diving_best_bound",
                token_budget=token_budget,
                beam_width=beam_width,
            ),
        ),
    }


def run_spike(
    mode: str,
    num_instances: int,
    num_tasks: int,
    num_machines: int,
    token_budget: int,
    beam_width: int,
    model_id: str,
    save_path: Path | None,
    selected_arms: set[str] | None = None,
) -> None:
    print(
        f"=== DualBnC Week 1 Spike | mode={mode} | instances={num_instances} "
        f"| P-SCO({num_tasks}x{num_machines}) | budget={token_budget} toks ==="
    )

    instances = [
        generate_psco_instance(
            instance_id=f"psco_{num_tasks}x{num_machines}_{i}",
            num_tasks=num_tasks,
            num_machines=num_machines,
            num_resources=2,
            num_semantic_rules=max(4, num_tasks - 2),
            capacity_tightness=1.20,
            seed=3000 + i,
        )
        for i in range(num_instances)
    ]

    mlx_runner = None
    if mode == "mlx":
        from src.llm.mlx_runner import MLXRunner

        mlx_runner = MLXRunner(model_id=model_id, seed=42)
        print(f"Loaded {model_id} in {mlx_runner.load_time_s:.2f}s")

    arms = make_arms(token_budget=token_budget, beam_width=beam_width)
    if selected_arms:
        arms = {k: v for k, v in arms.items() if k in selected_arms}
    records: list[dict] = []

    header = (
        f"{'Arm':<18} | {'Feas%':>6} | {'Opt%':>6} | {'AvgGap%':>8} | "
        f"{'AvgToks':>8} | {'AvgNodes':>8} | {'CutFath':>8} | {'Solver%':>7}"
    )
    print("\n" + header)
    print("-" * len(header))

    for arm_name, (oracle_kind, cfg) in arms.items():
        arm_results: list[tuple[PSCOInstance, SearchResult]] = []
        for idx, inst in enumerate(instances):
            prob = PSCOProblem(inst)
            oracle: DualOracle = (
                PSCOHiGHSOracle(inst)
                if oracle_kind == "lp"
                else OLPProxyOracle(inst, noise_std=12.0, seed=500 + idx)
            )
            if mode == "mock":
                proposer: DecisionProposer = MockProposer(
                    noise_std=10.0, tokens_per_call=120, seed=700 + idx
                )
            else:
                from src.llm.proposer import MLXDecisionProposer

                assert mlx_runner is not None
                proposer = MLXDecisionProposer(mlx_runner, max_tokens=64, temp=0.0)

            res = DualBnCEngine(prob, oracle, proposer, cfg).solve()
            arm_results.append((inst, res))

            assert inst.optimal_cost is not None
            rel_gap = (
                (res.best_cost - inst.optimal_cost) / inst.optimal_cost * 100.0
                if res.feasible
                else None
            )
            records.append(
                {
                    "arm": arm_name,
                    "instance_id": inst.instance_id,
                    "z_star": inst.optimal_cost,
                    "feasible": res.feasible,
                    "best_cost": res.best_cost if res.feasible else None,
                    "optimal": res.feasible and abs(res.best_cost - inst.optimal_cost) < 1e-5,
                    "rel_gap_pct": rel_gap,
                    "tokens_generated": res.stats.tokens_generated,
                    "nodes_expanded": res.stats.nodes_expanded,
                    "fathomed_dual_bound": res.stats.fathomed_dual_bound,
                    "fathomed_feas_cut": res.stats.fathomed_feas_cut,
                    "fathomed_opt_cut": res.stats.fathomed_opt_cut,
                    "fathomed_benders_cut": res.stats.fathomed_benders_cut,
                    "fathomed_rc_fixed": res.stats.fathomed_rc_fixed,
                    "oracle_time_ms": res.stats.oracle_time_ms,
                    "cut_extract_time_ms": res.stats.cut_extract_time_ms,
                    "llm_time_ms": res.stats.llm_time_ms,
                    "total_time_ms": res.stats.total_time_ms,
                }
            )

        feas_rate = 100.0 * sum(1 for _, r in arm_results if r.feasible) / len(arm_results)
        opt_rate = (
            100.0
            * sum(
                1
                for inst, r in arm_results
                if r.feasible and inst.optimal_cost is not None and abs(r.best_cost - inst.optimal_cost) < 1e-5
            )
            / len(arm_results)
        )
        gaps = [
            (r.best_cost - inst.optimal_cost) / inst.optimal_cost * 100.0
            for inst, r in arm_results
            if r.feasible and inst.optimal_cost is not None
        ]
        avg_gap = statistics.mean(gaps) if gaps else float("inf")
        avg_toks = statistics.mean(r.stats.tokens_generated for _, r in arm_results)
        avg_nodes = statistics.mean(r.stats.nodes_expanded for _, r in arm_results)
        avg_cut_fath = statistics.mean(
            r.stats.fathomed_feas_cut
            + r.stats.fathomed_opt_cut
            + r.stats.fathomed_benders_cut
            + r.stats.fathomed_rc_fixed
            for _, r in arm_results
        )
        total_ms = sum(r.stats.total_time_ms for _, r in arm_results)
        solver_ms = sum(r.stats.oracle_time_ms + r.stats.cut_extract_time_ms for _, r in arm_results)
        solver_pct = (100.0 * solver_ms / total_ms) if total_ms > 0 else 0.0

        print(
            f"{arm_name:<18} | {feas_rate:5.1f}% | {opt_rate:5.1f}% | {avg_gap:7.2f}% | "
            f"{avg_toks:8.1f} | {avg_nodes:8.1f} | {avg_cut_fath:8.1f} | {solver_pct:6.1f}%",
            flush=True,
        )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"\nSaved telemetry JSONL to {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mock", "mlx"], default="mock")
    parser.add_argument("--num-instances", type=int, default=40)
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--num-machines", type=int, default=4)
    parser.add_argument("--budget", type=int, default=16000)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--model", type=str, default="mlx-community/Qwen3.5-9B-4bit")
    parser.add_argument("--arms", type=str, default=None, help="Comma-separated subset of arms")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    save_path = Path(args.out) if args.out else None
    selected_arms = set(args.arms.split(",")) if args.arms else None
    run_spike(
        mode=args.mode,
        num_instances=args.num_instances,
        num_tasks=args.num_tasks,
        num_machines=args.num_machines,
        token_budget=args.budget,
        beam_width=args.beam_width,
        model_id=args.model,
        save_path=save_path,
        selected_arms=selected_arms,
    )


if __name__ == "__main__":
    main()
