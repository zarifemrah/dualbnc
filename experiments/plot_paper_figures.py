"""Generate consolidated publication-grade figures for the DualBnC manuscript (paper/figures/).

Produces:
  - paper/figures/fig2_pareto_all_suites.png       (4-panel Pareto curves across Suites A, B1, B2, C)
  - paper/figures/fig3_ablation_and_tightness.png  (Component Ladder w/ 95% CIs + Dual Tightness)
  - paper/figures/fig4_anytime_and_multimodel.png  (Anytime Gap Delta_t + Live MLX Multi-Model)
  - paper/figures/fig5_conformal_and_scaling.png   (Suite D Conformal Hybrid + Solver Scaling N=10..150)
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _wilson_half_width(p_pct: float, n: int) -> float:
    """95% Wilson score half-width in percentage points."""
    p = max(0.0, min(1.0, p_pct / 100.0))
    z = 1.96
    denom = 1.0 + z * z / n
    hw = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return 100.0 * hw


def plot_fig2_pareto_all_suites(out_dir: Path) -> None:
    suites = [
        ("Suite A: P-SCO (10×4, n=40)", _load_jsonl(Path("results/spike_week2_psco.jsonl"))),
        ("Suite B1: NATURAL PLAN Trip (N=8, n=40)", _load_jsonl(Path("results/spike_week2_natural_plan.jsonl"))),
        ("Suite B2: NATURAL PLAN Meeting (N=9, n=30)", _load_jsonl(Path("results/week4_meeting_planning.jsonl"))),
        ("Suite C: Cost-Aware PlanBench (BW-5, n=30)", _load_jsonl(Path("results/week4_planbench.jsonl"))),
    ]

    styles = {
        "Best-of-N": ("#94a3b8", ":", "x"),
        "ToT-DFS": ("#64748b", "--", "s"),
        "OLP-Proxy": ("#f59e0b", "-.", "^"),
        "Feas-CDCL": ("#3b82f6", "--", "D"),
        "DualBnC-Bounds": ("#10b981", "-", "o"),
        "DualBnC-Full": ("#dc2626", "-", "*"),
        "DualBnC-Full+Dom": ("#dc2626", "-", "*"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=200)
    for ax, (title, rows) in zip(axes.flat, suites, strict=True):
        grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
        budgets_set: set[int] = set()
        arms_present: set[str] = set()
        for r in rows:
            grouped[(r["arm"], r["budget"])].append(r)
            budgets_set.add(r["budget"])
            arms_present.add(r["arm"])
        budgets = sorted(budgets_set)

        for arm in ("Best-of-N", "ToT-DFS", "OLP-Proxy", "Feas-CDCL", "DualBnC-Bounds", "DualBnC-Full", "DualBnC-Full+Dom"):
            if arm not in arms_present:
                continue
            color, ls, marker = styles[arm]
            xs, ys = [], []
            for b in budgets:
                pts = grouped.get((arm, b), [])
                if not pts:
                    continue
                xs.append(statistics.mean(p["tokens_generated"] for p in pts) / 1000.0)
                ys.append(100.0 * sum(1 for p in pts if p["optimal"]) / len(pts))
            is_full = arm.startswith("DualBnC-Full")
            is_bounds = arm == "DualBnC-Bounds"
            label = "DualBnC (Full)" if is_full else arm
            ax.plot(
                xs,
                ys,
                label=label,
                color=color,
                linestyle=ls,
                marker=marker,
                markerfacecolor="none" if is_bounds else color,
                markeredgewidth=1.8 if is_bounds else 1.0,
                linewidth=2.5 if is_full else 1.7,
                markersize=10 if is_full else (7.5 if is_bounds else 5.5),
                zorder=5 if is_full else (4 if is_bounds else 3),
            )

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Avg Simulated Tokens (k)", fontsize=10)
        ax.set_ylabel("Exact Optimal Solve Rate (%)", fontsize=10)
        ax.set_ylim(-5, 108)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.3, loc="lower right", frameon=True)

    fig.suptitle(
        "Controlled Synthetic-Proposer Pareto Scaling Across Four Combinatorial Domains",
        fontsize=13.2,
        fontweight="bold",
    )
    plt.tight_layout()
    out_file = out_dir / "fig2_pareto_all_suites.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")


def plot_fig3_ablations(out_dir: Path) -> None:
    abl = json.loads(Path("results/week6_ablations.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=200)

    # Panel A: Component Ablation Ladder with 95% Wilson CIs (n=40)
    ladder = abl["component_ladder"]
    names = [r["arm"].replace("DualBnC ", "") for r in ladder]
    opts = [r["opt_pct"] for r in ladder]
    toks = [r["avg_toks"] / 1000.0 for r in ladder]
    errs = [_wilson_half_width(o, 40) for o in opts]
    colors = ["#64748b", "#3b82f6", "#10b981", "#059669", "#f97316", "#ea580c", "#dc2626"]

    y_pos = list(range(len(names)))
    bars = ax1.barh(y_pos, opts, xerr=errs, capsize=3, color=colors, alpha=0.88, ecolor="#334155")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Exact Optimal Solve Rate (%) at B=32k (95% Wilson CI, n=40)", fontsize=9.5)
    ax1.set_title("(a) Component Ablation Ladder (P-SCO 10×4)", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, 122)
    ax1.grid(True, axis="x", alpha=0.3)
    for bar, opt, tok, err in zip(bars, opts, toks, errs, strict=True):
        ax1.text(
            min(opt + err + 1.8, 102),
            bar.get_y() + bar.get_height() / 2,
            f"{opt:.1f}% ({tok:.1f}k)",
            va="center",
            fontsize=8.2,
        )

    # Panel B: Dual Tightness Phase Transition (Theorem 3)
    tight = abl["dual_tightness"]
    gammas = [r["gamma"] for r in tight]
    t_opts = [r["opt_pct"] for r in tight]
    t_toks = [r["avg_toks"] / 1000.0 for r in tight]

    ax2_r = ax2.twinx()
    l1 = ax2.plot(gammas, t_opts, color="#dc2626", marker="*", linewidth=2.5, markersize=10, label="Optimal Solve Rate (%)")
    l2 = ax2_r.plot(gammas, t_toks, color="#2563eb", linestyle="--", marker="o", linewidth=2.0, label="Avg Tokens Used (k)")
    ax2.set_xlabel(r"Dual Relaxation Tightness $\gamma$ ($0$=Prefix Cost, $1$=Full LP)", fontsize=10)
    ax2.set_ylabel("Exact Optimal Solve Rate (%)", color="#dc2626", fontsize=10)
    ax2_r.set_ylabel("Avg Simulated Tokens (k)", color="#2563eb", fontsize=10)
    ax2.set_title("(b) Dual Tightness Phase Transition (Theorem 3)", fontsize=11, fontweight="bold")
    ax2.set_ylim(-5, 105)
    ax2_r.set_ylim(10, 36)
    ax2.grid(True, alpha=0.3)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=9)

    plt.tight_layout()
    out_file = out_dir / "fig3_ablation_and_tightness.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")


def plot_fig4_anytime_and_multimodel(out_dir: Path) -> None:
    abl = json.loads(Path("results/week6_ablations.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=200)

    # Panel A: Anytime Optimality Gap Decay (Proposition 5)
    ns = abl["node_selection"]
    p_styles = {
        "best_bound": ("Best-Bound Only", "#f59e0b", "-.", "^"),
        "dfs": ("DFS Only", "#3b82f6", "--", "s"),
        "diving_best_bound": ("Diving-then-Best-Bound (DualBnC)", "#dc2626", "-", "*"),
    }
    for key, (label, color, ls, marker) in p_styles.items():
        curve = ns[key]["gap_curve"]
        xs = [int(k) / 1000.0 for k in curve]
        ys = [curve[k] for k in curve]
        ax1.plot(xs, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.3, markersize=7)

    ax1.set_xlabel("Simulated Token Budget (k)", fontsize=10)
    ax1.set_ylabel(r"Certified Anytime Gap $\Delta_t$ (%)", fontsize=10)
    ax1.set_title("(a) Anytime Optimality Gap Decay (Proposition 4)", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper right")

    # Panel B: Scaled Live Apple M6 MLX Results
    rev_qwen = _load_jsonl(Path("results/revision_mlx_qwen35_9b.jsonl"))
    rev_gemma = _load_jsonl(Path("results/revision_mlx_gemma3_12b.jsonl"))
    mlx_rows = (rev_qwen + rev_gemma) if (rev_qwen or rev_gemma) else (
        _load_jsonl(Path("results/week5_mlx_qwen35_9b.jsonl"))
        + _load_jsonl(Path("results/week5_mlx_gemma3_12b.jsonl"))
    )
    if mlx_rows:
        models = sorted({r["model"].split("/")[-1] for r in mlx_rows})
        arms = ["Feas-CDCL", "DualBnC-Bounds", "DualBnC-Full"]
        arm_colors = ["#3b82f6", "#10b981", "#dc2626"]
        width = 0.25
        x_base = list(range(len(models)))
        n_per_model = len([r for r in mlx_rows if r["model"].endswith(models[0]) and r["arm"] == "DualBnC-Full"])
        for a_idx, (arm, col) in enumerate(zip(arms, arm_colors, strict=True)):
            vals, errs = [], []
            for m in models:
                pts = [r for r in mlx_rows if r["model"].endswith(m) and r["arm"] == arm]
                pct = 100.0 * sum(1 for p in pts if p["optimal"]) / len(pts) if pts else 0.0
                vals.append(pct)
                errs.append(_wilson_half_width(pct, max(1, len(pts))))
            xs = [x + (a_idx - 1) * width for x in x_base]
            bars = ax2.bar(xs, vals, yerr=errs, capsize=3, width=width, label=arm, color=col, alpha=0.9, ecolor="#334155")
            for bar, v, e in zip(bars, vals, errs, strict=True):
                ax2.text(bar.get_x() + bar.get_width() / 2, min(v + e + 2.0, 102), f"{v:.1f}%", ha="center", fontsize=8.0)
        ax2.set_xticks(x_base)
        ax2.set_xticklabels(models, fontsize=9.5)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel(f"Exact Optimal Solve Rate (%) (n={n_per_model}/model)", fontsize=9.5)
        ax2.set_title("(b) Live Apple M6 MLX Multi-Model Evaluation (95% CI)", fontsize=11, fontweight="bold")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=8.5, loc="upper left")
    else:
        ax2.text(0.5, 0.5, "Live MLX results pending", ha="center", va="center")

    plt.tight_layout()
    out_file = out_dir / "fig4_anytime_and_multimodel.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")


def plot_fig5_conformal_and_scaling(out_dir: Path) -> None:
    sd = json.loads(Path("results/suite_d_summary.json").read_text())
    sc = json.loads(Path("results/revision_ablations_and_scaling.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=200)

    # Panel A: Suite D Conformal Hybrid Evaluation (Learned Ridge Surrogate: Opt% vs. Avg Gap%)
    keep_order = [
        "Classical-BnC (Infra-Only)",
        "Feas-CDCL",
        "OLP-Proxy (q=0)",
        "DualBnC-ExactLP",
        "DualBnC-Conformal (a=0.10)",
    ]
    by_name = {a["arm"]: a for a in sd["arms"]}
    arms = [by_name[k] for k in keep_order if k in by_name]
    short_map = {
        "Classical-BnC (Infra-Only)": "Classical\n(Infra-Only)",
        "Feas-CDCL": "Feas-CDCL",
        "OLP-Proxy (q=0)": "OLP-Proxy\n(q=0, cov=72%)",
        "DualBnC-ExactLP": "ExactLP\n(cov=100%)",
        "DualBnC-Conformal (a=0.10)": "Conformal\n(a=0.10, 100%)",
    }
    labels = [short_map[a["arm"]] for a in arms]
    opt_vals = [a["opt_pct"] for a in arms]
    gap_vals = [a["avg_gap_pct"] for a in arms]
    x = list(range(len(labels)))
    w = 0.36
    b1 = ax1.bar([i - w / 2 for i in x], opt_vals, width=w, color="#2563eb", label="Exact Opt Rate (%)")
    b2 = ax1.bar([i + w / 2 for i in x], gap_vals, width=w, color="#dc2626", label="Avg Suboptimality Gap (%)")
    for bar, v in zip(b1, opt_vals, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", fontsize=8.0)
    for bar, v in zip(b2, gap_vals, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.0, color="#b91c1c")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Percentage (%)", fontsize=10)
    ax1.set_title(r"(a) Suite D Learned Ridge Surrogate ($n_{\mathrm{tr}}=80, n_{\mathrm{cal}}=100, n_{\mathrm{te}}=50$)", fontsize=10.3, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.3, loc="upper right")

    # Panel B: Active-Fathoming Solver Scaling (N = 10..150, d = 0.6N, Proposition 3)
    rows = sc["solver_scaling"]
    nvars = [r["num_vars"] for r in rows]
    lin_200 = [r["lin_ovh_200tps_pct"] for r in rows]
    qx_200 = [r["qx_ovh_200tps_pct"] for r in rows]
    qxc_200 = [r["qxc_ovh_200tps_pct"] for r in rows]
    qxc_31 = [r["qxc_ovh_31tps_pct"] for r in rows]

    ax2.plot(nvars, lin_200, color="#dc2626", linestyle="--", marker="s", linewidth=2.0, label="Linear Deletion @ 200 tok/s")
    ax2.plot(nvars, qx_200, color="#f59e0b", linestyle="-.", marker="^", linewidth=2.2, label="QuickXplain (uncapped) @ 200 tok/s")
    ax2.plot(nvars, qxc_200, color="#2563eb", linestyle="-", marker="*", linewidth=2.5, markersize=9, label="QuickXplain (Cap=16) @ 200 tok/s")
    ax2.plot(nvars, qxc_31, color="#10b981", linestyle="-", marker="o", linewidth=2.0, label="QuickXplain (Cap=16) @ 31 tok/s")
    ax2.set_xlabel("LP Relaxation Size (Variables $N \\times M$, Active Fathoming at $d=0.6N$)", fontsize=9.5)
    ax2.set_ylabel("Solver Wall-Clock Share (%)", fontsize=10)
    ax2.set_ylim(-1.0, 31.0)
    ax2.set_title("(b) Active-Fathoming Solver Overhead (Proposition 3)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    plt.tight_layout()
    out_file = out_dir / "fig5_conformal_and_scaling.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")


def main() -> None:
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig2_pareto_all_suites(out_dir)
    plot_fig3_ablations(out_dir)
    plot_fig4_anytime_and_multimodel(out_dir)
    plot_fig5_conformal_and_scaling(out_dir)


if __name__ == "__main__":
    main()
