"""Generate Figure 1 architecture schematic + paired bootstrap 95% CIs for all main claims."""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt


def generate_fig1_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 4.6), dpi=200)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, lw=1.8):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h - 0.72, body, ha="center", va="top", fontsize=8.3, color="#334155", linespacing=1.32)

    # Title
    ax.text(
        7.0, 5.02,
        "DualBnC: MIP-Native Dual-Bounded Branch-and-Cut Architecture Over LLM Reasoning",
        ha="center", va="top", fontsize=12.2, fontweight="bold", color="#0f172a",
    )

    # Box 1: Frontier & Node Selector
    box(
        0.3, 2.55, 2.7, 1.95,
        "1. MIP Node Scheduler",
        "Diving-then-Best-Bound\nOpen Frontier $\\mathcal{Q}_t$\nIncumbent $z^{\\mathrm{inc}}$, Global $z^{\\mathrm{LB}}$\nAnytime Gap $\\Delta_t$",
        "#eff6ff", "#2563eb",
    )

    # Box 2: Pre-LLM Hard Controller Filter
    box(
        3.55, 2.55, 2.95, 1.95,
        "2. Hard Controller Filter",
        "Indexed Pre-LLM Pruning:\n• Type I Feas Cuts\n• Type IIa/IIb Opt & Benders\n• Reduced-Cost Fixing\n• 0-Tok Forced Single Choice",
        "#fef2f2", "#dc2626",
    )

    # Box 3: LLM Proposer + KV-Cache
    box(
        7.05, 2.55, 3.15, 1.95,
        "3. Autoregressive LLM",
        "Semantic Decision Proposer\n• Instance-Prefix KV Reuse\n• Ranked Candidate Proposals\n• Top-$K$ Prompt Cut Injection\n  [PRUNED RULES: ...]",
        "#f0fdf4", "#16a34a",
    )

    # Box 4: Exact Dual Oracle & Cut Engine
    box(
        10.75, 2.55, 2.95, 1.95,
        "4. Dual Oracle & Cuts",
        "HiGHS LP / Conformal Hybrid:\n• Admissible $\\underline{z}(v) = g + \\underline{h}$\n• Fathom if $\\underline{z}(v) \\geq z^{\\mathrm{inc}} - \\epsilon$\n• Weak-Duality Benders $\\Phi$\n• Deletion Opt/Feas Cores",
        "#fffbeb", "#d97706",
    )

    # Bottom bar: Persistent CutStore & Dominance Table
    box(
        2.2, 0.32, 9.6, 1.5,
        "Persistent Global CutStore $\\mathcal{K}_t$ & State-Dominance Transposition Table",
        "Type I Feasibility Nogoods (IIS / Semantic Cores)   |   "
        "Type IIa Bound-Core Optimality Cuts $(C_{\\mathrm{opt}}, \\tau)$\n"
        "Type IIb Global Linear Benders Cuts $\\Phi(P'; \\beta^*) \\geq z^{\\mathrm{inc}}$   |   "
        "Residual-Equivalence Dominance $\\sigma(P_v)$  [Exact Soundness]",
        "#f8fafc", "#475569", lw=1.6,
    )

    # Arrows top row
    arrow_kw = dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.8, color="#334155")
    ax.annotate("", xy=(3.50, 3.52), xytext=(3.05, 3.52), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.00, 3.52), xytext=(6.55, 3.52), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.70, 3.52), xytext=(10.25, 3.52), arrowprops=arrow_kw)

    # Feedback arrows to/from CutStore
    ax.annotate(
        "", xy=(11.85, 1.88), xytext=(12.2, 2.50),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", lw=1.6, color="#d97706"),
    )
    ax.text(12.85, 2.15, "Extract\nType I/II Cuts", fontsize=7.8, color="#b45309", ha="center")

    ax.annotate(
        "", xy=(5.0, 2.50), xytext=(5.0, 1.88),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", lw=1.6, color="#dc2626"),
    )
    ax.text(4.15, 2.15, "Indexed\nCut Filter", fontsize=7.8, color="#b91c1c", ha="center")

    ax.annotate(
        "", xy=(8.6, 2.50), xytext=(8.6, 1.88),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", lw=1.6, color="#16a34a"),
    )
    ax.text(9.55, 2.15, "Prompt Rules", fontsize=7.8, color="#15803d", ha="center")

    # Surviving children loop back to Frontier
    ax.annotate(
        "", xy=(1.65, 2.50), xytext=(2.2, 1.07),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", lw=1.5, color="#2563eb", connectionstyle="arc3,rad=-0.25"),
    )
    ax.text(0.95, 1.55, "Push Surviving\nNodes & Bounds", fontsize=7.8, color="#1d4ed8", ha="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def paired_bootstrap_ci(
    vals_a: list[float], vals_b: list[float], n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float]:
    """Return (mean_diff, ci_low, ci_high) for mean(vals_a - vals_b)."""
    rng = random.Random(seed)
    n = len(vals_a)
    diffs = [a - b for a, b in zip(vals_a, vals_b, strict=True)]
    mean_diff = statistics.mean(diffs)
    boots = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(statistics.mean(sample))
    boots.sort()
    return mean_diff, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def compute_bootstrap_table() -> None:
    print("\n=== PAIRED BOOTSTRAP 95% CIs (DualBnC-Full vs. Feas-CDCL) ===")
    checks = [
        ("P-SCO 10x4 (B=32k)", Path("results/spike_week2_psco.jsonl"), 32000, "DualBnC-Full", "Feas-CDCL"),
        ("NATURAL PLAN Trip N=8 (B=16k)", Path("results/spike_week2_natural_plan.jsonl"), 16000, "DualBnC-Full", "Feas-CDCL"),
        ("NATURAL PLAN Meeting N=9 (B=16k)", Path("results/week4_meeting_planning.jsonl"), 16000, "DualBnC-Full+Dom", "Feas-CDCL"),
        ("Cost-Aware PlanBench BW-5 (B=16k)", Path("results/week4_planbench.jsonl"), 16000, "DualBnC-Full+Dom", "Feas-CDCL"),
    ]
    out = {}
    for label, path, budget, arm_a, arm_b in checks:
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        by_a = {r["instance_id"]: r for r in rows if r["budget"] == budget and r["arm"] == arm_a}
        by_b = {r["instance_id"]: r for r in rows if r["budget"] == budget and r["arm"] == arm_b}
        ids = sorted(set(by_a) & set(by_b))

        opt_a = [100.0 if by_a[i]["optimal"] else 0.0 for i in ids]
        opt_b = [100.0 if by_b[i]["optimal"] else 0.0 for i in ids]
        tok_a = [float(by_a[i]["tokens_generated"]) for i in ids]
        tok_b = [float(by_b[i]["tokens_generated"]) for i in ids]

        d_opt, lo_opt, hi_opt = paired_bootstrap_ci(opt_a, opt_b)
        d_tok, lo_tok, hi_tok = paired_bootstrap_ci(tok_b, tok_a)  # positive = tokens saved!
        out[label] = {
            "n": len(ids),
            "opt_gain_pct": [round(d_opt, 2), round(lo_opt, 2), round(hi_opt, 2)],
            "tokens_saved": [round(d_tok, 1), round(lo_tok, 1), round(hi_tok, 1)],
        }
        print(
            f"  {label:<35} | Delta Opt%: +{d_opt:5.1f}% [{lo_opt:+.1f}%, {hi_opt:+.1f}%] | "
            f"Tokens Saved: {d_tok:7.1f} [{lo_tok:+.1f}, {hi_tok:+.1f}]"
        )
    Path("results/bootstrap_cis.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    generate_fig1_architecture(Path("paper/figures/fig1_architecture.png"))
    compute_bootstrap_table()
