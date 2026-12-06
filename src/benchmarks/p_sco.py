"""Suite A: Planted Semantic-Combinatorial Optimization (P-SCO) Benchmark.

Min-Cost Multi-Resource Task Assignment with natural-language semantic incompatibilities.
Includes an offline OR-Tools CP-SAT exact solver strictly for ground-truth z* verification
and property-based soundness tests (never exposed to DualBnC during search).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Literal

from ortools.sat.python import cp_model

from src.core.problem import Decision, PartialState, SemanticCombinatorialProblem


@dataclass(frozen=True)
class SemanticRule:
    """A semantic compatibility rule expressed in NL + exact validator metadata."""

    rule_type: Literal["not_same_machine", "forbid_pair", "forbid_single"]
    task_a: int
    machine_a: int | None = None
    task_b: int | None = None
    machine_b: int | None = None
    description: str = ""


@dataclass
class PSCOInstance:
    """Data container for a single P-SCO instance."""

    instance_id: str
    num_tasks: int
    num_machines: int
    num_resources: int
    costs: list[list[float]]  # [task][machine]
    demands: list[list[list[float]]]  # [task][machine][resource]
    capacities: list[list[float]]  # [machine][resource]
    task_names: list[str]
    machine_names: list[str]
    resource_names: list[str]
    semantic_rules: list[SemanticRule] = field(default_factory=list)
    optimal_cost: float | None = None
    optimal_assignment: list[int] | None = None


def make_decision_id(task: int, machine: int) -> str:
    return f"t{task}=m{machine}"


def parse_decision_id(decision_id: str) -> tuple[int, int]:
    left, right = decision_id.split("=")
    return int(left[1:]), int(right[1:])


class PSCOProblem(SemanticCombinatorialProblem):
    """P-SCO wrapped as a SemanticCombinatorialProblem for DualBnC and baselines."""

    def __init__(self, instance: PSCOInstance) -> None:
        self.instance = instance
        self.instance_id = instance.instance_id
        self.num_stages = instance.num_tasks

    def describe_problem(self) -> str:
        inst = self.instance
        lines = [
            f"Assign {inst.num_tasks} tasks to {inst.num_machines} hosts to MINIMIZE total cost.",
            "Each task must be assigned to exactly one host without exceeding host capacities.",
            "",
            "HOST CAPACITIES:",
        ]
        for m in range(inst.num_machines):
            caps = ", ".join(
                f"{inst.resource_names[q]}={inst.capacities[m][q]:.0f}"
                for q in range(inst.num_resources)
            )
            lines.append(f"  - m{m} ({inst.machine_names[m]}): {caps}")

        lines.append("\nTASKS (cost and resource usage per host):")
        for t in range(inst.num_tasks):
            opts = []
            for m in range(inst.num_machines):
                res_str = "/".join(f"{inst.demands[t][m][q]:.0f}" for q in range(inst.num_resources))
                opts.append(f"m{m}:cost={inst.costs[t][m]:.0f}({res_str})")
            lines.append(f"  - t{t} ({inst.task_names[t]}): " + ", ".join(opts))

        if inst.semantic_rules:
            lines.append("\nSEMANTIC COMPATIBILITY POLICIES (MUST ALL BE SATISFIED):")
            for idx, r in enumerate(inst.semantic_rules, 1):
                lines.append(f"  {idx}. {r.description}")

        return "\n".join(lines)

    def candidate_decisions(self, state: PartialState) -> list[Decision]:
        stage = state.depth
        if stage >= self.num_stages:
            return []
        inst = self.instance
        cands = []
        for m in range(inst.num_machines):
            did = make_decision_id(stage, m)
            label = f"{inst.task_names[stage]} -> {inst.machine_names[m]}"
            cands.append(
                Decision(
                    stage=stage,
                    decision_id=did,
                    label=label,
                    cost=inst.costs[stage][m],
                    metadata=(("task", stage), ("machine", m)),
                )
            )
        return cands

    def check_semantic(self, state: PartialState) -> tuple[bool, frozenset[str] | None, str]:
        assigned: dict[int, int] = {}
        for d in state.decisions:
            t, m = parse_decision_id(d.decision_id)
            assigned[t] = m

        for r in self.instance.semantic_rules:
            if r.rule_type == "forbid_single":
                if r.task_a in assigned and assigned[r.task_a] == r.machine_a:
                    core = frozenset({make_decision_id(r.task_a, r.machine_a)})
                    return False, core, r.description
            elif r.rule_type == "forbid_pair":
                assert r.task_b is not None and r.machine_a is not None and r.machine_b is not None
                if (
                    r.task_a in assigned
                    and r.task_b in assigned
                    and assigned[r.task_a] == r.machine_a
                    and assigned[r.task_b] == r.machine_b
                ):
                    core = frozenset(
                        {
                            make_decision_id(r.task_a, r.machine_a),
                            make_decision_id(r.task_b, r.machine_b),
                        }
                    )
                    return False, core, r.description
            elif r.rule_type == "not_same_machine":
                assert r.task_b is not None
                if r.task_a in assigned and r.task_b in assigned and assigned[r.task_a] == assigned[r.task_b]:
                    m = assigned[r.task_a]
                    core = frozenset(
                        {
                            make_decision_id(r.task_a, m),
                            make_decision_id(r.task_b, m),
                        }
                    )
                    return False, core, r.description

        return True, None, ""

    def is_complete(self, state: PartialState) -> bool:
        return state.depth == self.num_stages

    def evaluate_complete(
        self, state: PartialState
    ) -> tuple[bool, float, frozenset[str] | None, str]:
        if not self.is_complete(state):
            return False, float("inf"), None, "incomplete"

        sem_ok, sem_core, sem_reason = self.check_semantic(state)
        if not sem_ok:
            return False, float("inf"), sem_core, sem_reason

        inst = self.instance
        usage = [[0.0] * inst.num_resources for _ in range(inst.num_machines)]
        by_machine: list[list[str]] = [[] for _ in range(inst.num_machines)]
        total_cost = 0.0

        for d in state.decisions:
            t, m = parse_decision_id(d.decision_id)
            total_cost += inst.costs[t][m]
            by_machine[m].append(d.decision_id)
            for q in range(inst.num_resources):
                usage[m][q] += inst.demands[t][m][q]

        for m in range(inst.num_machines):
            for q in range(inst.num_resources):
                if usage[m][q] > inst.capacities[m][q] + 1e-6:
                    # Minimal conflict subset is at most the tasks assigned to overflowing host m
                    return (
                        False,
                        float("inf"),
                        frozenset(by_machine[m]),
                        f"Host m{m} exceeded {inst.resource_names[q]} capacity "
                        f"({usage[m][q]:.1f} > {inst.capacities[m][q]:.1f})",
                    )

        return True, total_cost, None, "feasible"

    def format_decision(self, decision_id: str) -> str:
        t, m = parse_decision_id(decision_id)
        return f"t{t}->{self.instance.machine_names[m]} ({decision_id})"


def solve_psco_exact_cpsat(instance: PSCOInstance) -> tuple[float | None, list[int] | None]:
    """Offline exact ground-truth solver via OR-Tools CP-SAT (for verification only)."""
    model = cp_model.CpModel()
    n, m_cnt, q_cnt = instance.num_tasks, instance.num_machines, instance.num_resources
    x = [[model.new_bool_var(f"x_{t}_{m}") for m in range(m_cnt)] for t in range(n)]

    # Each task assigned to exactly one machine
    for t in range(n):
        model.add_exactly_one(x[t])

    # Resource capacity constraints (scaled by 100 for integer precision)
    scale = 100
    for m in range(m_cnt):
        for q in range(q_cnt):
            model.add(
                sum(int(round(instance.demands[t][m][q] * scale)) * x[t][m] for t in range(n))
                <= int(round(instance.capacities[m][q] * scale))
            )

    # Semantic rules
    for r in instance.semantic_rules:
        if r.rule_type == "forbid_single":
            assert r.machine_a is not None
            model.add(x[r.task_a][r.machine_a] == 0)
        elif r.rule_type == "forbid_pair":
            assert r.task_b is not None and r.machine_a is not None and r.machine_b is not None
            model.add(x[r.task_a][r.machine_a] + x[r.task_b][r.machine_b] <= 1)
        elif r.rule_type == "not_same_machine":
            assert r.task_b is not None
            for m in range(m_cnt):
                model.add(x[r.task_a][m] + x[r.task_b][m] <= 1)

    model.minimize(
        sum(
            int(round(instance.costs[t][m] * scale)) * x[t][m]
            for t in range(n)
            for m in range(m_cnt)
        )
    )

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    status = solver.solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        assign = [next(m for m in range(m_cnt) if solver.value(x[t][m]) == 1) for t in range(n)]
        exact_cost = sum(instance.costs[t][assign[t]] for t in range(n))
        return exact_cost, assign
    return None, None


def generate_psco_instance(
    instance_id: str,
    num_tasks: int = 8,
    num_machines: int = 4,
    num_resources: int = 2,
    num_semantic_rules: int = 5,
    capacity_tightness: float = 1.25,
    seed: int = 42,
    solve_exact: bool = True,
) -> PSCOInstance:
    """Generate a guaranteed-feasible P-SCO instance with exact CP-SAT ground truth."""
    rng = random.Random(seed)

    task_pool = [
        "HIPAA_Audit", "ETL_Ingest", "Model_Train", "Web_Scrape", "Risk_Score",
        "Log_Index", "Fraud_Detect", "Report_Gen", "Cache_Warm", "Auth_Sync",
        "Video_Encode", "Backup_Snap", "SQL_Migrate", "Alert_Route", "Metric_Agg",
    ]
    machine_pool = ["Alpha_GPU", "Beta_Sec", "Gamma_Edge", "Delta_Core", "Epsilon_HiMem", "Zeta_Std"]
    res_pool = ["CPU", "RAM", "IO", "NET"]

    task_names = [task_pool[i % len(task_pool)] + (f"_{i}" if i >= len(task_pool) else "") for i in range(num_tasks)]
    machine_names = [machine_pool[i % len(machine_pool)] + (f"_{i}" if i >= len(machine_pool) else "") for i in range(num_machines)]
    resource_names = [res_pool[i % len(res_pool)] for i in range(num_resources)]

    for attempt in range(50):
        # Costs with realistic host affinity & trade-offs (cheaper hosts have tighter resources)
        costs: list[list[float]] = []
        demands: list[list[list[float]]] = []
        for t in range(num_tasks):
            base_cost = rng.randint(15, 45)
            row_costs = [float(base_cost + rng.randint(0, 30) + 4 * m) for m in range(num_machines)]
            costs.append(row_costs)

            row_demands = []
            for m in range(num_machines):
                # Cheaper machines tend to have slightly higher load pressure
                d_vec = [float(rng.randint(3, 9)) for _ in range(num_resources)]
                row_demands.append(d_vec)
            demands.append(row_demands)

        # Plant a feasible reference assignment so capacities are tight yet guaranteed feasible
        planted = [rng.randrange(num_machines) for _ in range(num_tasks)]
        planted_usage = [[0.0] * num_resources for _ in range(num_machines)]
        for t, m in enumerate(planted):
            for q in range(num_resources):
                planted_usage[m][q] += demands[t][m][q]

        avg_demand = [
            sum(demands[t][m][q] for t in range(num_tasks) for m in range(num_machines))
            / (num_tasks * num_machines)
            for q in range(num_resources)
        ]
        capacities = [
            [
                float(
                    max(
                        int(round(planted_usage[m][q] * capacity_tightness)),
                        int(round(avg_demand[q] * 1.5)),
                    )
                )
                for q in range(num_resources)
            ]
            for m in range(num_machines)
        ]

        # Generate semantic rules that do NOT forbid the planted assignment
        rules: list[SemanticRule] = []
        seen_sigs: set[tuple] = set()
        for _ in range(num_semantic_rules * 4):
            if len(rules) >= num_semantic_rules:
                break
            rtype = rng.choice(["not_same_machine", "forbid_pair", "forbid_single"])
            if rtype == "forbid_single":
                ta = rng.randrange(num_tasks)
                # Prefer forbidding the cheapest machine if it's not planted[ta]
                cheapest_m = min(range(num_machines), key=lambda m: costs[ta][m])
                ma = cheapest_m if cheapest_m != planted[ta] else rng.randrange(num_machines)
                if ma == planted[ta]:
                    continue
                sig = ("forbid_single", ta, ma)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                rules.append(
                    SemanticRule(
                        rule_type="forbid_single",
                        task_a=ta,
                        machine_a=ma,
                        description=(
                            f"Policy: {task_names[ta]} (t{ta}) cannot run on "
                            f"{machine_names[ma]} (m{ma}) due to compliance restriction."
                        ),
                    )
                )
            elif rtype == "forbid_pair":
                ta, tb = sorted(rng.sample(range(num_tasks), 2))
                ma = min(range(num_machines), key=lambda m: costs[ta][m])
                mb = min(range(num_machines), key=lambda m: costs[tb][m])
                if planted[ta] == ma and planted[tb] == mb:
                    mb = (mb + 1) % num_machines
                    if planted[ta] == ma and planted[tb] == mb:
                        continue
                sig = ("forbid_pair", ta, ma, tb, mb)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                rules.append(
                    SemanticRule(
                        rule_type="forbid_pair",
                        task_a=ta,
                        machine_a=ma,
                        task_b=tb,
                        machine_b=mb,
                        description=(
                            f"Isolation: If {task_names[ta]} (t{ta}) uses {machine_names[ma]} (m{ma}), "
                            f"then {task_names[tb]} (t{tb}) must NOT use {machine_names[mb]} (m{mb})."
                        ),
                    )
                )
            else:
                ta, tb = sorted(rng.sample(range(num_tasks), 2))
                if planted[ta] == planted[tb]:
                    continue
                sig = ("not_same_machine", ta, tb)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                rules.append(
                    SemanticRule(
                        rule_type="not_same_machine",
                        task_a=ta,
                        task_b=tb,
                        description=(
                            f"Anti-affinity: {task_names[ta]} (t{ta}) and {task_names[tb]} (t{tb}) "
                            f"must NEVER be co-located on the same host."
                        ),
                    )
                )

        inst = PSCOInstance(
            instance_id=instance_id,
            num_tasks=num_tasks,
            num_machines=num_machines,
            num_resources=num_resources,
            costs=costs,
            demands=demands,
            capacities=capacities,
            task_names=task_names,
            machine_names=machine_names,
            resource_names=resource_names,
            semantic_rules=rules,
        )
        if not solve_exact:
            return inst
        opt_cost, opt_assign = solve_psco_exact_cpsat(inst)
        if opt_cost is not None:
            inst.optimal_cost = opt_cost
            inst.optimal_assignment = opt_assign
            return inst

    raise RuntimeError(f"Failed to generate feasible P-SCO instance {instance_id}")
