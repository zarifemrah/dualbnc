"""Generate publication-grade Pareto scaling & pruning breakdown figures from Week 2 JSONL."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plot_pareto_and_pruning(
    psco_path: Path = Path("results/spike_week2_psco.jsonl"),
    np_path: Path = Path("results/spike_week2_natural_plan.jsonl"),
    out_dir: Path = Path("results/figures"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = [
        ("Suite A: P-SCO (10×4, 40 inst.)", load_jsonl(psco_path)),
        ("Suite B: NATURAL PLAN Trip (N=8, 40 inst.)", load_jsonl(np_path)),
    ]

    arm_styles = {
        "Best-of-N": ("#94a3b8", ":", "x"),
        "ToT-DFS": ("#64748b", "--", "s"),
        "OLP-Proxy": ("#f59e0b", "-.", "^"),
        "Feas-CDCL": ("#3b82f6", "--", "D"),
        "DualBnC-Bounds": ("#10b981", "-", "o"),
        "DualBnC-Full": ("#dc2626", "-", "*"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    for ax, (title, rows) in zip(axes, datasets, strict=True):
        grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
        budgets_set: set[int] = set()
        for r in rows:
            grouped[(r["arm"], r["budget"])].append(r)
            budgets_set.add(r["budget"])
        budgets = sorted(budgets_set)

        for arm, (color, ls, marker) in arm_styles.items():
            xs, ys = [], []
            for b in budgets:
                pts = grouped.get((arm, b), [])
                if not pts:
                    continue
                avg_toks = statistics.mean(p["tokens_generated"] for p in pts) / 1000.0
                opt_pct = 100.0 * sum(1 for p in pts if p["optimal"]) / len(pts)
                xs.append(avg_toks)
                ys.append(opt_pct)
            lw = 2.6 if arm == "DualBnC-Full" else 1.7
            ms = 9 if arm == "DualBnC-Full" else 6
            ax.plot(xs, ys, label=arm, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=ms)

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Average Generated Tokens (k)", fontsize=11)
        ax.set_ylabel("Exact Optimal Solve Rate (%)", fontsize=11)
        ax.set_ylim(-3, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True, fontsize=9, loc="lower right")

    fig.suptitle(
        "DualBnC Week 2 Feasibility Spike: Exact Optimality vs. Token Budget",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    pareto_file = out_dir / "week2_pareto_optimality.png"
    plt.savefig(pareto_file, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pareto_file}")

    # Figure 2: Pruning Breakdown Stacked Bars at B=16k
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    for ax, (title, rows) in zip(axes2, datasets, strict=True):
        b16 = [r for r in rows if r["budget"] == 16000]
        arms = ["Feas-CDCL", "DualBnC-Bounds", "DualBnC-Full"]
        expanded = []
        dual_b = []
        feas_c = []
        opt_c = []
        for arm in arms:
            pts = [r for r in b16 if r["arm"] == arm]
            expanded.append(statistics.mean(p["nodes_expanded"] for p in pts))
            dual_b.append(statistics.mean(p["fathomed_dual_bound"] for p in pts))
            feas_c.append(statistics.mean(p["fathomed_feas_cut"] for p in pts))
            opt_c.append(
                statistics.mean(
                    p["fathomed_opt_cut"] + p["fathomed_benders_cut"] + p["fathomed_rc_fixed"]
                    for p in pts
                )
            )

        x = range(len(arms))
        ax.bar(x, expanded, label="Nodes Expanded (LLM Calls)", color="#64748b")
        ax.bar(x, dual_b, bottom=expanded, label="Fathomed: Admissible Dual Bound", color="#10b981")
        b2 = [a + b for a, b in zip(expanded, dual_b, strict=True)]
        ax.bar(x, feas_c, bottom=b2, label="Fathomed: Type I Feasibility Cuts", color="#3b82f6")
        b3 = [a + b for a, b in zip(b2, feas_c, strict=True)]
        ax.bar(x, opt_c, bottom=b3, label="Fathomed: Type II Opt/Benders/RC", color="#dc2626")

        ax.set_xticks(list(x))
        ax.set_xticklabels(arms, fontsize=10)
        ax.set_title(f"{title} (B=16k)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Avg Nodes per Instance", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    prune_file = out_dir / "week2_pruning_breakdown.png"
    plt.savefig(prune_file, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {prune_file}")


if __name__ == "__main__":
    plot_pareto_and_pruning()
