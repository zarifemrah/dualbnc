"""Week 4 Benchmark Expansion Sweep: Suite C (Costed Blocksworld) & Suite B (Meeting Planning)."""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

from src.baselines.cot_bon import run_best_of_n
from src.benchmarks.cost_planbench import (
    BlocksworldHiGHSOracle,
    CostedBlocksworldInstance,
    CostedBlocksworldProblem,
    generate_blocksworld_instance,
)
from src.benchmarks.meeting_planning import (
    MeetingPlanningHiGHSOracle,
    MeetingPlanningInstance,
    MeetingPlanningProblem,
    load_natural_plan_meeting,
)
from src.benchmarks.natural_plan import (
    TripPlanningHiGHSOracle,
    TripPlanningInstance,
    TripPlanningProblem,
    load_natural_plan_trip,
)
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.core.problem import PartialState
from src.llm.proposer import ClassicalGreedyProposer, ClassicalRandomProposer, MockProposer
from src.oracles.base import BoundResult, DualOracle


class BlocksworldOLPProxyOracle(DualOracle):
    """Heuristic PRM-like noisy value proxy (non-admissible) for Costed Blocksworld."""

    def __init__(self, instance: CostedBlocksworldInstance, noise_std: float = 15.0, seed: int = 42) -> None:
        self.base = BlocksworldHiGHSOracle(instance)
        self.noise_std = noise_std
        self.rng = random.Random(seed)

    def bound(self, state: PartialState) -> BoundResult:
        res = self.base.bound(state)
        if not res.feasible:
            return res
        noisy = max(state.prefix_cost, res.lower_bound + self.rng.gauss(0.0, self.noise_std))
        return BoundResult(feasible=True, lower_bound=noisy, solve_time_ms=res.solve_time_ms)


class MeetingOLPProxyOracle(DualOracle):
    """Heuristic PRM-like noisy value proxy (non-admissible) for Meeting Planning."""

    def __init__(self, instance: MeetingPlanningInstance, noise_std: float = 1.2, seed: int = 42) -> None:
        self.base = MeetingPlanningHiGHSOracle(instance)
        self.noise_std = noise_std
        self.rng = random.Random(seed)

    def bound(self, state: PartialState) -> BoundResult:
        res = self.base.bound(state)
        if not res.feasible:
            return res
        noisy = max(0.0, res.lower_bound + self.rng.gauss(0.0, self.noise_std))
        return BoundResult(feasible=True, lower_bound=noisy, solve_time_ms=res.solve_time_ms)


class TripOLPProxyOracle(DualOracle):
    """Heuristic PRM-like noisy value proxy (non-admissible) for Trip Planning."""

    def __init__(self, instance: TripPlanningInstance, noise_std: float = 45.0, seed: int = 42) -> None:
        self.base = TripPlanningHiGHSOracle(instance)
        self.noise_std = noise_std
        self.rng = random.Random(seed)

    def bound(self, state: PartialState) -> BoundResult:
        res = self.base.bound(state)
        if not res.feasible:
            return res
        noisy = max(state.prefix_cost, res.lower_bound + self.rng.gauss(0.0, self.noise_std))
        return BoundResult(feasible=True, lower_bound=noisy, solve_time_ms=res.solve_time_ms)


def run_suite(
    suite_name: str,
    instances: list,
    budgets: list[int],
    beam_width: int,
    noise_std: float,
    out_path: Path,
) -> None:
    print(f"\n================ WEEK 4 BENCHMARK: {suite_name.upper()} ({len(instances)} inst.) ================")
    records: list[dict] = []

    for budget in budgets:
        print(f"\n--- Budget B = {budget} tokens ---")
        header = (
            f"{'Arm':<18} | {'Feas%':>6} | {'Opt%':>6} | {'AvgGap%':>8} | "
            f"{'AvgToks':>8} | {'AvgNodes':>8} | {'BoundFath':>9} | {'DomFath':>8}"
        )
        print(header)
        print("-" * len(header))

        for arm in (
            "Best-of-N",
            "ToT-DFS",
            "OLP-Proxy",
            "Feas-CDCL",
            "DualBnC-Bounds",
            "DualBnC-Full+Dom",
            "Classical-BnC-Greedy",
            "Classical-BnC-Random",
        ):
            arm_res = []
            for idx, inst in enumerate(instances):
                if suite_name == "planbench":
                    prob = CostedBlocksworldProblem(inst)
                    oracle: DualOracle = (
                        BlocksworldOLPProxyOracle(inst, seed=600 + idx)
                        if arm == "OLP-Proxy"
                        else BlocksworldHiGHSOracle(inst)
                    )
                    z_star = float(inst.optimal_cost)
                elif suite_name == "trip_n10":
                    prob = TripPlanningProblem(inst)
                    oracle = (
                        TripOLPProxyOracle(inst, seed=600 + idx)
                        if arm == "OLP-Proxy"
                        else TripPlanningHiGHSOracle(inst)
                    )
                    z_star = float(inst.optimal_cost)
                else:
                    prob = MeetingPlanningProblem(inst)
                    oracle = (
                        MeetingOLPProxyOracle(inst, seed=600 + idx)
                        if arm == "OLP-Proxy"
                        else MeetingPlanningHiGHSOracle(inst)
                    )
                    z_star = float(inst.optimal_missed)

                if arm == "Classical-BnC-Greedy":
                    proposer = ClassicalGreedyProposer()
                elif arm == "Classical-BnC-Random":
                    proposer = ClassicalRandomProposer(seed=1100 + idx)
                else:
                    proposer = MockProposer(noise_std=noise_std, tokens_per_call=120, seed=1100 + idx)

                if arm == "Best-of-N":
                    res = run_best_of_n(prob, proposer, token_budget=budget)
                else:
                    if arm == "ToT-DFS":
                        cfg = DualBnCConfig(
                            use_dual_bounds=False,
                            use_feas_cuts=False,
                            use_opt_cuts=False,
                            use_linear_benders_cuts=False,
                            use_rc_fixing=False,
                            use_dominance_cuts=False,
                            node_selection="dfs",
                            token_budget=budget,
                            beam_width=beam_width,
                        )
                    elif arm == "OLP-Proxy":
                        cfg = DualBnCConfig(
                            use_dual_bounds=True,
                            use_feas_cuts=False,
                            use_opt_cuts=False,
                            use_linear_benders_cuts=False,
                            use_rc_fixing=False,
                            use_dominance_cuts=False,
                            node_selection="diving_best_bound",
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
                            use_dominance_cuts=False,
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
                            use_dominance_cuts=False,
                            node_selection="diving_best_bound",
                            token_budget=budget,
                            beam_width=beam_width,
                        )
                    else:
                        cfg = DualBnCConfig(
                            use_dual_bounds=True,
                            use_feas_cuts=True,
                            use_opt_cuts=True,
                            use_linear_benders_cuts=False,
                            use_rc_fixing=(suite_name == "trip_n10"),
                            use_dominance_cuts=True,
                            node_selection="diving_best_bound",
                            token_budget=budget,
                            beam_width=beam_width,
                        )
                    res = DualBnCEngine(prob, oracle, proposer, cfg).solve()

                arm_res.append((z_star, res))
                denom = max(abs(z_star), 1.0)
                rel_gap = (res.best_cost - z_star) / denom * 100.0 if res.feasible else None
                records.append(
                    {
                        "suite": suite_name,
                        "budget": budget,
                        "arm": arm,
                        "instance_id": inst.instance_id,
                        "z_star": z_star,
                        "feasible": res.feasible,
                        "optimal": res.feasible and abs(res.best_cost - z_star) < 1e-5,
                        "certified_optimal": res.certified_optimal,
                        "branching_truncated": res.branching_truncated,
                        "rel_gap_pct": rel_gap,
                        "tokens_generated": res.stats.tokens_generated,
                        "nodes_expanded": res.stats.nodes_expanded,
                        "fathomed_dual_bound": res.stats.fathomed_dual_bound,
                        "fathomed_dominance": res.stats.fathomed_dominance,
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
                (r.best_cost - z) / max(abs(z), 1.0) * 100.0
                for z, r in arm_res
                if r.feasible
            ]
            avg_gap = statistics.mean(gaps) if gaps else float("inf")
            avg_toks = statistics.mean(r.stats.tokens_generated for _, r in arm_res)
            avg_nodes = statistics.mean(r.stats.nodes_expanded for _, r in arm_res)
            avg_bf = statistics.mean(r.stats.fathomed_dual_bound for _, r in arm_res)
            avg_dom = statistics.mean(r.stats.fathomed_dominance for _, r in arm_res)
            print(
                f"{arm:<18} | {feas_pct:5.1f}% | {opt_pct:5.1f}% | {avg_gap:7.2f}% | "
                f"{avg_toks:8.1f} | {avg_nodes:8.1f} | {avg_bf:9.1f} | {avg_dom:8.1f}",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"Saved {len(records)} records to {out_path}")


def main() -> None:
    bw_insts = [
        generate_blocksworld_instance(
            instance_id=f"bw5_{i}",
            num_blocks=5,
            num_forbidden_stacks=2,
            max_depth=8,
            seed=8000 + i,
        )
        for i in range(30)
    ]
    run_suite(
        suite_name="planbench",
        instances=bw_insts,
        budgets=[4000, 8000, 16000],
        beam_width=25,  # Complete branching width for 5-block Blocksworld (max 20 legal moves)
        noise_std=10.0,
        out_path=Path("results/week4_planbench.jsonl"),
    )

    mp_insts = load_natural_plan_meeting(num_people=9, limit=30, solve_exact=True)
    run_suite(
        suite_name="meeting_planning",
        instances=mp_insts,
        budgets=[4000, 8000, 16000],
        beam_width=10,
        noise_std=5.0,
        out_path=Path("results/week4_meeting_planning.jsonl"),
    )

    trip10_insts = load_natural_plan_trip(num_cities=10, limit=30, costed=True, solve_exact=True)
    run_suite(
        suite_name="trip_n10",
        instances=trip10_insts,
        budgets=[4000, 8000, 16000],
        beam_width=10,
        noise_std=40.0,
        out_path=Path("results/week4_trip_n10.jsonl"),
    )


if __name__ == "__main__":
    main()
