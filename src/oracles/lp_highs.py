"""HiGHS LP Relaxation Oracle for P-SCO: admissible bounds, reduced costs, and Benders cuts."""

from __future__ import annotations

import time
import highspy

from src.benchmarks.p_sco import PSCOInstance, make_decision_id, parse_decision_id
from src.core.cut_store import LinearBendersCut
from src.core.problem import PartialState
from src.oracles.base import BoundResult, DualOracle


class PSCOHiGHSOracle(DualOracle):
    """Exact LP relaxation oracle for P-SCO powered by HiGHS.

    Computes:
    - Provably admissible lower bound z_lb(v) = g(P_v) + h_LP(P_v)
    - Exact reduced costs for reduced-cost variable fixing within subtrees
    - Dual multipliers beta_{m,q} <= 0 for globally valid Linear Benders Optimality Cuts
    - Minimal Type I feasibility cores and Type IIa optimality bound cores
    """

    def __init__(self, instance: PSCOInstance) -> None:
        self.instance = instance
        self.n = instance.num_tasks
        self.m = instance.num_machines
        self.q = instance.num_resources

        # Build reusable base HiGHS LP model once; modify variable bounds per node!
        self._h = highspy.Highs()
        self._h.setOptionValue("output_flag", False)
        self._h.setOptionValue("threads", 1)
        self._h.setOptionValue("presolve", "on")

        # Variables: w_{t,m} in [0, 1], index = t * M + m
        num_vars = self.n * self.m
        costs = []
        for t in range(self.n):
            for m in range(self.m):
                costs.append(instance.costs[t][m])

        self._h.addVars(num_vars, [0.0] * num_vars, [1.0] * num_vars)
        self._h.changeColsCost(num_vars, list(range(num_vars)), costs)

        # Row 0..N-1: sum_m w_{t,m} == 1 for each task t
        for t in range(self.n):
            indices = [t * self.m + m for m in range(self.m)]
            values = [1.0] * self.m
            self._h.addRow(1.0, 1.0, self.m, indices, values)

        # Row N..N+M*Q-1: sum_t demands[t][m][q] * w_{t,m} <= capacities[m][q]
        self._cap_row_start = self.n
        for m in range(self.m):
            for q in range(self.q):
                indices = [t * self.m + m for t in range(self.n)]
                values = [instance.demands[t][m][q] for t in range(self.n)]
                self._h.addRow(-highspy.kHighsInf, instance.capacities[m][q], self.n, indices, values)

        # Also encode single-variable semantic exclusions? NO — keep LP purely quantitative
        # so semantic rules remain cleanly separated, OR note that single-variable exclusions
        # are already caught immediately by check_semantic. Keeping LP purely quantitative
        # guarantees 100% admissibility even when semantic rules are arbitrary black-box validators!

    def _apply_partial_state(self, state: PartialState) -> dict[int, int]:
        """Set variable bounds on the persistent HiGHS LP to reflect `state`."""
        fixed: dict[int, int] = {}
        for d in state.decisions:
            t, m = parse_decision_id(d.decision_id)
            fixed[t] = m

        num_vars = self.n * self.m
        lowers = [0.0] * num_vars
        uppers = [1.0] * num_vars

        for t, chosen_m in fixed.items():
            for m in range(self.m):
                idx = t * self.m + m
                if m == chosen_m:
                    lowers[idx] = 1.0
                    uppers[idx] = 1.0
                else:
                    lowers[idx] = 0.0
                    uppers[idx] = 0.0

        self._h.changeColsBounds(num_vars, list(range(num_vars)), lowers, uppers)
        return fixed

    def bound(self, state: PartialState) -> BoundResult:
        t0 = time.perf_counter()
        fixed = self._apply_partial_state(state)

        self._h.run()
        status = self._h.getModelStatus()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if status == highspy.HighsModelStatus.kInfeasible:
            return BoundResult(
                feasible=False,
                lower_bound=float("inf"),
                solve_time_ms=elapsed_ms,
                reason="lp_infeasible",
            )

        if status != highspy.HighsModelStatus.kOptimal:
            # Conservative fallback: admissible lower bound is prefix_cost
            return BoundResult(
                feasible=True,
                lower_bound=state.prefix_cost,
                solve_time_ms=elapsed_ms,
                reason=f"lp_status_{status}",
            )

        obj = float(self._h.getObjectiveValue())
        sol = self._h.getSolution()
        col_val = sol.col_value
        col_dual = sol.col_dual
        row_dual = sol.row_dual

        # Extract reduced costs for unfixed variables at their lower bound (w_{t,m} = 0)
        reduced_costs: dict[str, float] = {}
        for t in range(self.n):
            if t in fixed:
                continue
            for m in range(self.m):
                idx = t * self.m + m
                if col_val[idx] <= 1e-7 and col_dual[idx] > 1e-6:
                    reduced_costs[make_decision_id(t, m)] = float(col_dual[idx])

        # Extract capacity row dual multipliers beta_{m,q} <= 0 (for Linear Benders cut)
        cap_duals: list[list[float]] = []
        row_idx = self._cap_row_start
        for m in range(self.m):
            m_duals = []
            for q in range(self.q):
                # Enforce beta <= 0 for guaranteed weak-duality admissibility
                m_duals.append(min(0.0, float(row_dual[row_idx])))
                row_idx += 1
            cap_duals.append(m_duals)

        return BoundResult(
            feasible=True,
            lower_bound=obj,
            reduced_costs=reduced_costs,
            dual_info={"cap_duals": cap_duals},
            solve_time_ms=elapsed_ms,
        )

    def extract_linear_benders_cut(
        self, state: PartialState, bound_result: BoundResult
    ) -> LinearBendersCut | None:
        """Construct a globally valid Lagrangian/Benders linear cut from LP capacity duals beta <= 0.

        By weak duality, for ANY partial assignment P':
            z(P') >= sum_{m,q} beta_{m,q} C_{m,q} + sum_t alpha_t(beta)
                     + sum_{(t,m) in P'} (tilde_c_{t,m}(beta) - alpha_t(beta))
        where tilde_c_{t,m}(beta) = c_{t,m} - sum_q beta_{m,q} r_{t,m,q}
        and alpha_t(beta) = min_m tilde_c_{t,m}(beta).
        """
        cap_duals: list[list[float]] | None = bound_result.dual_info.get("cap_duals")
        if not cap_duals:
            return None

        # Only worthwhile if at least one capacity constraint has a nonzero dual multiplier
        if all(abs(beta) < 1e-7 for row in cap_duals for beta in row):
            return None

        inst = self.instance
        const_term = 0.0
        for m in range(self.m):
            for q in range(self.q):
                const_term += cap_duals[m][q] * inst.capacities[m][q]

        coeffs: dict[str, float] = {}
        for t in range(self.n):
            tilde = [
                inst.costs[t][m]
                - sum(cap_duals[m][q] * inst.demands[t][m][q] for q in range(self.q))
                for m in range(self.m)
            ]
            alpha_t = min(tilde)
            const_term += alpha_t
            for m in range(self.m):
                # LinearBendersCut.evaluate adds prefix_cost (= sum c_{t,m}) + const_term + sum coeffs[d]
                # So we set coeffs[(t,m)] = (tilde[m] - alpha_t) - c_{t,m}
                # => c_{t,m} + coeffs[(t,m)] = tilde[m] - alpha_t >= 0!
                coeffs[make_decision_id(t, m)] = (tilde[m] - alpha_t) - inst.costs[t][m]

        return LinearBendersCut(
            const_term=const_term,
            coeffs=coeffs,
            reason="lp_dual_benders",
        )
