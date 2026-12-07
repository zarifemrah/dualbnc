# DualBnC: Dual-Bounded Branch-and-Cut Over LLM Reasoning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24951065.svg)](https://doi.org/10.5281/zenodo.24951065)
[![Preprint (Zenodo)](https://img.shields.io/badge/Preprint-Zenodo-1d4ed8.svg)](https://zenodo.org/records/24951065)
[![PDF](https://img.shields.io/badge/PDF-paper%2Fmain.pdf-blue.svg)](paper/main.pdf)
[![Blog Post](https://img.shields.io/badge/Blog-opentheorie.org-10b981.svg)](http://www.opentheorie.org/2026/12/why-ai-reasoning-hits-walland-how-70.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

**Official implementation, benchmarks, proofs, and reproducible experimental logs for *DualBnC: Dual-Bounded Branch-and-Cut Over LLM Reasoning*.**

- **Full Technical Paper (Zenodo Preprint, DOI):** [10.5281/zenodo.24951065](https://doi.org/10.5281/zenodo.24951065) · [Zenodo Record](https://zenodo.org/records/24951065) · [Direct PDF (`paper/main.pdf`)](paper/main.pdf)
- **Plain-English Blog Post:** [openTHEORIE (`DualBnC` overview)](http://www.opentheorie.org/2026/12/why-ai-reasoning-hits-walland-how-70.html) · [Markdown version (`docs/BLOG_POST.md`)](docs/BLOG_POST.md)
- **Quick Casual Summary:** [`docs/CASUAL_EXPLAINER.md`](docs/CASUAL_EXPLAINER.md)

---

## Overview

**`DualBnC`** flips the prevailing "LLM-for-OR" paradigm by embedding 70 years of Mixed-Integer Programming (MIP) search theory directly inside an autoregressive LLM's test-time search loop. At every partial search node, a sub-millisecond dual-bounding engine (`HiGHS` LP relaxation or split-conformal hybrid oracle) computes a provably admissible lower bound $\underline{z}(v) = g(v) + \underline{h}(v)$, tracks certified anytime optimality gaps $\Delta_t$, and enforces five sound pruning mechanisms:

1. **Type I Feasibility Cuts** (minimal infeasible cores from semantic validators or LP infeasibility)
2. **Type IIa Bound-Core Optimality Cuts** (linear deletion & divide-and-conquer `QuickXplain` cores $(C_{\text{opt}}, \tau)$)
3. **Type IIb Weak-Duality Linear Benders Cuts** (globally valid $O(|P'|)$ linear dual functionals $\Phi(P'; \beta^*)$)
4. **Reduced-Cost Variable Fixing** (subtree variable elimination prior to LLM invocation)
5. **Residual-Equivalence State-Dominance Cuts** (exact transposition pruning with acyclic creation-order tie-breaking)

![DualBnC Architecture](paper/figures/fig1_architecture.png)

---

## Headline Results

### 1. Live Local Multi-Model Apple Silicon Evaluations ($n=96$ Live Instances, $B=800$ Real Tokens)
Evaluated locally via `mlx-lm` across 4 domains (`P-SCO`, `NATURAL PLAN Trip`, Cost-Aware `PlanBench` with complete branching width $k=25$, and Suite D `HybridNLAlloc`, $n=12$/domain = $48$ instances per model):

| Model Family ($n=48$) | `Feas-CDCL` (Opt% / Toks) | `DualBnC-Bounds` (Opt% / Toks) | **`DualBnC-Full` (Opt% / Toks)** | Gain vs.\ `Feas-CDCL` [95% CI] | Solver % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-9B-4bit`** | 27.1% / 667 | 62.5% / 481 | **75.0% / 455** | **+47.9 pts** $[+31.2, +62.5]$ | 0.03% |
| **`gemma-3-12b-it-4bit`** | 39.6% / 677 | 60.4% / 519 | **70.8% / 495** | **+31.2 pts** $[+14.6, +47.9]$ | 0.02% |

- Instance-level shared-prefix KV-cache reuse achieves a **`7.28×` prefill speedup** (`806.8 ms` → `110.8 ms`).

### 2. Controlled Synthetic-Proposer Scaling & Zero-Token `Classical-BnC` Reference
Explicitly separated from live-LLM runs to isolate search-engine asymptotics up to 32k simulated tokens (paired bootstrap 95% CIs, 5,000 resamples):

| Suite ($n$, Budget) | `Feas-CDCL` | **`DualBnC-Full`** | $\Delta$ Opt% [95% CI] | Token Reduction | `Classical-BnC` (0 Toks) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **P-SCO $10\times 4$** ($40$, $32\text{k}$) | 15.0% / 32.0k | **92.5% / 16.1k** | $+77.5\%$ $[+65.0, +90.0]$ | $2.0\times$ | 100.0% (symbolic) |
| **NAT. PLAN Trip $N=8$** ($40$, $16\text{k}$) | 95.0% / 3.9k | **100.0% / 2.5k** | $+5.0\%$ $[0.0, +12.5]$ | $1.6\times$ | 100.0% (symbolic) |
| **NAT. PLAN Trip $N=10$** ($30$, $16\text{k}$) | 73.3% / 10.3k | **86.7% / 6.1k** | $+13.3\%$ $[+3.3, +26.7]$ | $1.7\times$ | 100.0% (symbolic) |
| **NAT. PLAN Meet $N=9$** ($30$, $16\text{k}$) | 43.3% / 16.1k | **100.0% / 2.9k** | $+56.7\%$ $[+40.0, +73.3]$ | $5.6\times$ | 100.0% (symbolic) |
| **Cost PlanBench BW-5** ($30$, $16\text{k}$) | 6.7% / 16.1k | **100.0% / 0.6k** | $+93.3\%$ $[+83.3, +100.0]$ | **$27.3\times$** | 100.0% (symbolic) |
| **Suite D `HybridNLAlloc`** ($50$, $16\text{k}$, Ridge) | 54.0% / 16.1k | **74.0% / 12.5k** | $+20.0\%$ $[0.0, +38.0]$ | $1.3\times$ | **0.0%** (47.2% gap, infra-only) |

---

## Repository Structure

```text
├── src/
│   ├── core/          # DualBnCEngine, CutStore, SearchNode, Problem interface
│   ├── oracles/       # HiGHS LP oracles, Linear Deletion & QuickXplain, ConformalHybridOracle
│   ├── benchmarks/    # Suites A (P-SCO), B1 (Trip), B2 (Meeting), C (PlanBench), D (HybridNLAlloc)
│   ├── baselines/     # Best-of-N, One-Shot & Iterative Self-Debugging Text-to-MILP
│   └── llm/           # DecisionProposer, ClassicalGreedy/Random, MockProposer, MLXRunner
├── experiments/       # Reproducible benchmark, ablation, scaling, live MLX, and figure scripts
├── tests/             # Soundness, admissibility, QuickXplain, beam-truncation & conformal tests
├── results/           # Archived JSONL telemetry logs and bootstrap CI summaries
├── paper/             # LaTeX source (main.tex, references.bib), figures/, and compiled main.pdf
└── docs/              # Plain-English blog post (BLOG_POST.md), casual explainer, proof notes
```

---

## Quickstart & Reproducibility

### Installation
```bash
uv sync  # or: pip install -e .
```

### Run Soundness & Unit Tests (CPU, ~20s)
```bash
pytest tests -q -k "not kv_cache"
```

### Reproduce Benchmarks, Conformal Suite D, Scaling & Figures
```bash
# Controlled synthetic-proposer Pareto sweeps + Classical-BnC baselines
PYTHONPATH=. python experiments/spike_week2.py --tasks psco,natural_plan --budgets 4000,8000,16000,32000 --num-instances 40
PYTHONPATH=. python experiments/benchmark_week4.py

# Suite D (HybridNLAlloc) learned Ridge surrogate + split-conformal evaluation
PYTHONPATH=. python experiments/benchmark_suite_d_conformal.py

# State-dominance ablations + active-fathoming QuickXplain scaling (N = 10..150)
PYTHONPATH=. python experiments/ablation_scaling_and_dominance.py

# Live local Apple Silicon MLX evaluation (requires Apple Silicon + mlx-lm)
PYTHONPATH=. python experiments/eval_revision_mlx.py \
  --model mlx-community/Qwen3.5-9B-4bit --num-instances 12 --budget 800 \
  --out results/revision_mlx_qwen35_9b.jsonl --extras

# Regenerate all publication figures (paper/figures/)
PYTHONPATH=. python experiments/generate_fig1_and_stats.py
PYTHONPATH=. python experiments/plot_paper_figures.py
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{zarifoglu2026dualbnc,
  title={{DualBnC}: Dual-Bounded Branch-and-Cut Over {LLM} Reasoning},
  author={Zarifoglu, Emrah},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.24951065},
  url={https://doi.org/10.5281/zenodo.24951065}
}
```

## License

Released under the MIT License.
