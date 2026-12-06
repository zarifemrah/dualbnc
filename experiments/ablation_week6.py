"""Week 6 Deep Ablation Matrix & Anytime Optimality Gap Curves.

Runs three publication ablations on Suite A P-SCO(10x4) (40 instances):
  1. Full Component Ablation Ladder (ToT -> +Feas -> +LPBounds -> +OptCore -> +Benders -> +RC)
  2. Node Selection Policy & Anytime Gap Delta_t Decay (DFS vs Best-Bound vs Diving-Best-Bound)
  3. Dual Relaxation Tightness Sweep gamma in {0.0, 0.25, 0.50, 0.75, 1.00} (Theorem 2)
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from src.benchmarks.p_sco import PSCOProblem, generate_psco_instance
from src.core.engine import DualBnCConfig, DualBnCEngine
from src.core.problem import PartialState
from src.llm.proposer import MockProposer
from src.oracles.base import BoundResult, DualOracle
from src.oracles.lp_highs import PSCOHiGHSOracle


class InterpolatedTightnessOracle(DualOracle):
    """Interpolates bound between prefix_cost (gamma=0) and full LP bound (gamma=1)."""

    def __init__(self, base_oracle: DualOracle, gamma: float) -> None:
        self.base = base_oracle
        self.gamma = gamma

    def bound(self, state: PartialState) -> BoundResult:
        res = self.base.bound(state)
        if not res.feasible:
            return res
        h_lp = max(0.0, res.lower_bound - state.prefix_cost)
        return BoundResult(
            feasible=True,
            lower_bound=state.prefix_cost + self.gamma * h_lp,
            reduced_costs=res.reduced_costs if self.gamma >= 0.999 else {},
            dual_info=res.dual_info,
            solve_time_ms=res.solve_time_ms,
        )


def main() -> None:
    num_instances = 40
    instances = [
        generate_psco_instance(
            instance_id=f"abl_10x4_{i}",
            num_tasks=10,
            num_machines=4,
            num_resources=2,
            num_semantic_rules=8,
            capacity_tightness=1.20,
            seed=4000 + i,
        )
        for i in range(num_instances)
    ]

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # ------------------------------------------------------------------
    # Ablation 1: Component Ablation Ladder (B = 32,000 tokens)
    # ------------------------------------------------------------------
    print("=== ABLATION 1: Component Ladder on P-SCO(10x4), 40 inst., B=32k ===")
    ladder_cfgs = {
        "ToT-DFS": DualBnCConfig(
            use_dual_bounds=False, use_feas_cuts=False, use_opt_cuts=False,
            use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
            node_selection="dfs", token_budget=32000, beam_width=4,
        ),
        "Feas-CDCL (+Type I)": DualBnCConfig(
            use_dual_bounds=False, use_feas_cuts=True, use_opt_cuts=False,
            use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
            node_selection="dfs", token_budget=32000, beam_width=4,
        ),
        "DualBnC (Bounds Only)": DualBnCConfig(
            use_dual_bounds=True, use_feas_cuts=False, use_opt_cuts=False,
            use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
            node_selection="diving_best_bound", token_budget=32000, beam_width=4,
        ),
        "DualBnC (+Type I Feas)": DualBnCConfig(
            use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=False,
            use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
            node_selection="diving_best_bound", token_budget=32000, beam_width=4,
        ),
        "DualBnC (+Type IIa OptCore)": DualBnCConfig(
            use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=True,
            use_linear_benders_cuts=False, use_rc_fixing=False, use_dominance_cuts=False,
            node_selection="diving_best_bound", token_budget=32000, beam_width=4,
        ),
        "DualBnC (+Type IIb Benders)": DualBnCConfig(
            use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=True,
            use_linear_benders_cuts=True, use_rc_fixing=False, use_dominance_cuts=False,
            node_selection="diving_best_bound", token_budget=32000, beam_width=4,
        ),
        "DualBnC (Full + RC Fixing)": DualBnCConfig(
            use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=True,
            use_linear_benders_cuts=True, use_rc_fixing=True, use_dominance_cuts=False,
            node_selection="diving_best_bound", token_budget=32000, beam_width=4,
        ),
    }

    ladder_rows = []
    for name, cfg in ladder_cfgs.items():
        opt_cnt = 0
        toks_list, gaps_list, cuts_list = [], [], []
        for idx, inst in enumerate(instances):
            assert inst.optimal_cost is not None
            res = DualBnCEngine(
                PSCOProblem(inst),
                PSCOHiGHSOracle(inst),
                MockProposer(noise_std=10.0, tokens_per_call=120, seed=900 + idx),
                cfg,
            ).solve()
            toks_list.append(res.stats.tokens_generated)
            cuts_list.append(
                res.stats.fathomed_feas_cut
                + res.stats.fathomed_opt_cut
                + res.stats.fathomed_benders_cut
                + res.stats.fathomed_rc_fixed
            )
            if res.feasible:
                if abs(res.best_cost - inst.optimal_cost) < 1e-5:
                    opt_cnt += 1
                gaps_list.append((res.best_cost - inst.optimal_cost) / inst.optimal_cost * 100.0)
        row = {
            "arm": name,
            "opt_pct": 100.0 * opt_cnt / num_instances,
            "avg_gap_pct": statistics.mean(gaps_list) if gaps_list else float("inf"),
            "avg_toks": statistics.mean(toks_list),
            "avg_cut_fath": statistics.mean(cuts_list),
        }
        ladder_rows.append(row)
        print(
            f"  {name:<28} | Opt={row['opt_pct']:5.1f}% | Gap={row['avg_gap_pct']:5.2f}% | "
            f"Toks={row['avg_toks']:7.1f} | CutFath={row['avg_cut_fath']:6.1f}"
        )
    summary["component_ladder"] = ladder_rows

    # ------------------------------------------------------------------
    # Ablation 2: Node Selection Policy & Anytime Gap Trajectory (Prop. 4)
    # ------------------------------------------------------------------
    print("\n=== ABLATION 2: Node Selection & Anytime Gap Decay (Prop. 4, B=32k) ===")
    checkpoints = [2000, 4000, 6000, 8000, 12000, 16000, 24000, 32000]
    node_sel_data = {}
    for policy in ("dfs", "best_bound", "diving_best_bound"):
        cfg = DualBnCConfig(
            use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=True,
            use_linear_benders_cuts=True, use_rc_fixing=True, use_dominance_cuts=False,
            node_selection=policy, token_budget=32000, beam_width=4,
        )
        # Track certified dual gap Delta_t = (z_inc - z_lb) / z_inc at each token checkpoint
        gap_at_cp: dict[int, list[float]] = {cp: [] for cp in checkpoints}
        opt_cnt = 0
        toks_list = []
        for idx, inst in enumerate(instances):
            assert inst.optimal_cost is not None
            res = DualBnCEngine(
                PSCOProblem(inst),
                PSCOHiGHSOracle(inst),
                MockProposer(noise_std=10.0, tokens_per_call=120, seed=900 + idx),
                cfg,
            ).solve()
            toks_list.append(res.stats.tokens_generated)
            if res.feasible and abs(res.best_cost - inst.optimal_cost) < 1e-5:
                opt_cnt += 1
            traj = res.stats.trajectory
            for cp in checkpoints:
                # Find last trajectory point with tokens <= cp
                valid = [pt for pt in traj if pt[0] <= cp]
                _, zi, zlb = valid[-1] if valid else traj[0]
                if zi < float("inf") and zlb > -float("inf"):
                    gap_pct = max(0.0, (zi - zlb) / max(abs(zi), 1e-9) * 100.0)
                else:
                    gap_pct = 50.0  # Capped sentinel when no incumbent yet
                gap_at_cp[cp].append(gap_pct)

        curve = {str(cp): round(statistics.mean(gap_at_cp[cp]), 3) for cp in checkpoints}
        node_sel_data[policy] = {
            "opt_pct": 100.0 * opt_cnt / num_instances,
            "avg_toks": statistics.mean(toks_list),
            "gap_curve": curve,
        }
        print(
            f"  {policy:<18} | Opt={100*opt_cnt/num_instances:5.1f}% | "
            f"AvgToks={statistics.mean(toks_list):7.1f} | "
            f"Gap@4k={curve['4000']:5.2f}% | Gap@16k={curve['16000']:5.2f}% | Gap@32k={curve['32000']:5.2f}%"
        )
    summary["node_selection"] = node_sel_data

    # ------------------------------------------------------------------
    # Ablation 3: Dual Tightness Sweep (Theorem 2 Validation)
    # ------------------------------------------------------------------
    print("\n=== ABLATION 3: Dual Tightness Sweep gamma in [0, 1] (Theorem 2, B=32k) ===")
    tightness_rows = []
    for gamma in (0.0, 0.25, 0.5, 0.75, 1.0):
        cfg = DualBnCConfig(
            use_dual_bounds=True, use_feas_cuts=True, use_opt_cuts=True,
            use_linear_benders_cuts=(gamma >= 0.999), use_rc_fixing=(gamma >= 0.999),
            use_dominance_cuts=False, node_selection="diving_best_bound",
            token_budget=32000, beam_width=4,
        )
        opt_cnt = 0
        toks_list, nodes_list = [], []
        for idx, inst in enumerate(instances):
            assert inst.optimal_cost is not None
            oracle = InterpolatedTightnessOracle(PSCOHiGHSOracle(inst), gamma=gamma)
            res = DualBnCEngine(
                PSCOProblem(inst),
                oracle,
                MockProposer(noise_std=10.0, tokens_per_call=120, seed=900 + idx),
                cfg,
            ).solve()
            toks_list.append(res.stats.tokens_generated)
            nodes_list.append(res.stats.nodes_expanded)
            if res.feasible and abs(res.best_cost - inst.optimal_cost) < 1e-5:
                opt_cnt += 1
        row = {
            "gamma": gamma,
            "opt_pct": 100.0 * opt_cnt / num_instances,
            "avg_toks": statistics.mean(toks_list),
            "avg_nodes": statistics.mean(nodes_list),
        }
        tightness_rows.append(row)
        print(
            f"  gamma={gamma:4.2f} | Opt={row['opt_pct']:5.1f}% | "
            f"AvgToks={row['avg_toks']:7.1f} | AvgNodes={row['avg_nodes']:6.1f}"
        )
    summary["dual_tightness"] = tightness_rows

    out_file = out_dir / "week6_ablations.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Week 6 ablation summary to {out_file}")


if __name__ == "__main__":
    main()
