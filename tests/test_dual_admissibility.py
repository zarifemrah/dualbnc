"""Property-based tests asserting dual admissibility: z_lb(v) <= z*(v) across 1,000+ nodes."""

from __future__ import annotations

import random

from src.benchmarks.p_sco import PSCOProblem, generate_psco_instance, make_decision_id
from src.core.problem import Decision, PartialState
from src.oracles.lp_highs import PSCOHiGHSOracle


def test_lp_dual_bound_admissibility_along_optimal_paths() -> None:
    """For 50 random P-SCO instances and every prefix of the exact CP-SAT optimal solution,
    verify:
      1. LP relaxation is ALWAYS feasible on every prefix of x*
      2. z_lb(prefix) <= z* + 1e-6 (admissibility)
      3. z_lb(prefix) is monotonically non-decreasing with depth
      4. Linear Benders cuts extracted from ANY random node NEVER overestimate z*
      5. Reduced-cost variable fixing at any prefix of x* NEVER fixes out x*[t]
    """
    nodes_checked = 0
    benders_cuts_checked = 0

    for seed in range(50):
        inst = generate_psco_instance(
            instance_id=f"adm_{seed}",
            num_tasks=8,
            num_machines=4,
            num_resources=2,
            num_semantic_rules=6,
            capacity_tightness=1.2,
            seed=1000 + seed,
        )
        assert inst.optimal_cost is not None and inst.optimal_assignment is not None
        z_star = inst.optimal_cost
        opt_assign = inst.optimal_assignment

        prob = PSCOProblem(inst)
        oracle = PSCOHiGHSOracle(inst)

        opt_decisions = [
            Decision(
                stage=t,
                decision_id=make_decision_id(t, opt_assign[t]),
                label=f"t{t}->m{opt_assign[t]}",
                cost=inst.costs[t][opt_assign[t]],
            )
            for t in range(inst.num_tasks)
        ]
        opt_full_state = PartialState(
            decisions=tuple(opt_decisions),
            prefix_cost=sum(d.cost for d in opt_decisions),
        )
        opt_ids = opt_full_state.decision_ids

        # 1-3 & 5: Check every prefix of optimal trajectory
        state = PartialState()
        prev_lb = -float("inf")
        for t in range(inst.num_tasks + 1):
            res = oracle.bound(state)
            nodes_checked += 1
            assert res.feasible, f"LP infeasible on optimal prefix at seed={seed}, depth={t}"
            assert res.lower_bound <= z_star + 1e-5, (
                f"Admissibility violated at seed={seed}, depth={t}: "
                f"lb={res.lower_bound} > z*={z_star}"
            )
            assert res.lower_bound >= prev_lb - 1e-5, (
                f"Monotonicity violated at seed={seed}, depth={t}: {res.lower_bound} < {prev_lb}"
            )
            prev_lb = res.lower_bound

            # Reduced-cost fixing soundness: if z_inc >= z*, never fix out any optimal decision!
            for future_t in range(t, inst.num_tasks):
                opt_did = make_decision_id(future_t, opt_assign[future_t])
                rc = res.reduced_costs.get(opt_did, 0.0)
                assert res.lower_bound + rc <= z_star + 1e-5, (
                    f"Reduced cost fixing would prune optimal {opt_did}: "
                    f"lb={res.lower_bound} + rc={rc} > z*={z_star}"
                )

            if t < inst.num_tasks:
                state = state.extend(opt_decisions[t])

        # 4: Generate 15 random partial states and verify Linear Benders cuts never cut x*
        rng = random.Random(seed + 9999)
        for _ in range(15):
            depth = rng.randint(1, inst.num_tasks - 1)
            rstate = PartialState()
            for t in range(depth):
                m = rng.randrange(inst.num_machines)
                rstate = rstate.extend(
                    Decision(
                        stage=t,
                        decision_id=make_decision_id(t, m),
                        label=f"t{t}->m{m}",
                        cost=inst.costs[t][m],
                    )
                )
            rres = oracle.bound(rstate)
            nodes_checked += 1
            if rres.feasible:
                bcut = oracle.extract_linear_benders_cut(rstate, rres)
                if bcut is not None:
                    benders_cuts_checked += 1
                    val_on_opt = bcut.evaluate(opt_ids, opt_full_state.prefix_cost)
                    assert val_on_opt <= z_star + 1e-5, (
                        f"Linear Benders cut violated soundness! val_on_opt={val_on_opt} > z*={z_star}"
                    )

    assert nodes_checked >= 1000
    assert benders_cuts_checked > 0
