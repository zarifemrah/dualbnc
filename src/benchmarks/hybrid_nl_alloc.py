"""Suite D: Hybrid Natural-Language Policy & Multi-Resource Allocation (HybridNLAlloc).

A genuinely hybrid semantic-combinatorial benchmark combining:
  1. Hard quantitative multi-resource capacities & monetary infrastructure costs (bounded by HiGHS LP).
  2. Non-symbolic natural-language workload/cluster compliance & affinity rubrics whose semantic
     penalties c_sem(x) are NOT given as explicit numerical tables in the problem prompt—only as
     natural-language policy descriptions.

This suite provides an end-to-end testbed for:
  - Theorem 2 (ConformalHybridOracle): exact HiGHS quantitative LP bound + split-conformal
    calibrated semantic residual estimator h_hat_sem(P_v) - q_hat_{1-alpha}.
  - Genuine LLM semantic branching value over policy-blind Classical B&B.
  - Structural limitations of static Text-to-MILP compilation when semantic penalties are prose-only.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import highspy
from ortools.sat.python import cp_model

from src.core.problem import Decision, PartialState, SemanticCombinatorialProblem
from src.oracles.base import BoundResult, DualOracle


@dataclass(frozen=True)
class ClusterProfile:
    cluster_id: int
    name: str
    region: str
    hipaa_compliant: bool
    dedicated_gpu: bool
    preemptible: bool
    isolated_tenant: bool
    description: str


@dataclass(frozen=True)
class WorkloadProfile:
    workload_id: int
    name: str
    requires_hipaa: bool
    needs_low_jitter_gpu: bool
    stateful_critical: bool
    sensitive_data: bool
    untrusted_public: bool
    description: str


@dataclass
class HybridNLAllocInstance:
    """Data container for a Suite D (HybridNLAlloc) instance."""

    instance_id: str
    clusters: list[ClusterProfile]
    workloads: list[WorkloadProfile]
    num_resources: int
    infra_costs: list[list[float]]  # [workload][cluster]
    demands: list[list[list[float]]]  # [workload][cluster][resource]
    capacities: list[list[float]]  # [cluster][resource]
    # Hidden semantic penalty rubric weights (evaluated by oracle/validator, NOT printed as numbers)
    hipaa_penalty: float = 45.0
    jitter_penalty: float = 30.0
    preemption_penalty: float = 35.0
    coloc_risk_penalty: float = 40.0
    optimal_cost: float | None = None
    optimal_assignment: list[int] | None = None
    # Per-prefix exact remaining semantic cost along optimal_assignment (for calibration/verification)
    optimal_sem_remaining: list[float] = field(default_factory=list)


_CLUSTER_TEMPLATES: list[tuple[str, str, bool, bool, bool, bool, str]] = [
    (
        "EU-Frankfurt-Gov",
        "EU",
        True,
        False,
        False,
        True,
        "Sovereign EU government-grade cluster with signed HIPAA/GDPR BAA, dedicated isolated VPC, standard CPU nodes (no high-speed GPU interconnect), non-preemptible SLA.",
    ),
    (
        "US-East-GPU-Dedicated",
        "US",
        True,
        True,
        False,
        True,
        "Enterprise US-East bare-metal GPU cluster with signed HIPAA BAA, InfiniBand low-jitter interconnect, single-tenant isolation, non-preemptible.",
    ),
    (
        "US-West-Spot-Shared",
        "US",
        False,
        True,
        True,
        False,
        "Low-cost preemptible spot GPU pool in US-West; shared multi-tenant network, NO HIPAA compliance BAA, instances may be reclaimed with 30s notice.",
    ),
    (
        "AP-Tokyo-Edge-Standard",
        "AP",
        False,
        False,
        False,
        False,
        "General-purpose Asia-Pacific edge cluster; stable non-preemptible VMs, shared tenant networking, no HIPAA certification, CPU-only nodes.",
    ),
]

_WORKLOAD_TEMPLATES: list[tuple[str, bool, bool, bool, bool, bool, str]] = [
    (
        "Patient-MRI-Inference",
        True,
        True,
        True,
        True,
        False,
        "Hospital MRI diagnostic model processing protected health records (PHI); requires HIPAA compliance, low-jitter GPU acceleration, cannot tolerate sudden preemption, and must avoid noisy untrusted co-tenants.",
    ),
    (
        "Clinical-EHR-Vault",
        True,
        False,
        True,
        True,
        False,
        "Primary electronic health record transactional database; strict HIPAA compliance and non-preemptible persistence required; sensitive patient data must stay isolated from untrusted web scrapers.",
    ),
    (
        "Realtime-Surgical-Vision",
        True,
        True,
        True,
        False,
        False,
        "Low-latency operating-room video assist; needs HIPAA-covered infrastructure, dedicated GPU interconnect, and guaranteed non-preemptible uptime.",
    ),
    (
        "Public-Web-Scraper",
        False,
        False,
        False,
        False,
        True,
        "Stateless external web crawler ingesting untrusted third-party HTML; fault-tolerant to preemption, no compliance requirements, considered an untrusted noisy neighbor.",
    ),
    (
        "Ad-Click-Batch-ETL",
        False,
        False,
        False,
        False,
        True,
        "Interruptible batch clickstream aggregator processing public third-party feeds; handles spot preemption gracefully, untrusted public ingress.",
    ),
    (
        "LLM-Embedding-Backfill",
        False,
        True,
        False,
        False,
        False,
        "Offline vector embedding job; benefits from GPU acceleration, checkpointed every minute so spot preemption is acceptable, non-sensitive public docs.",
    ),
    (
        "Financial-Ledger-Core",
        False,
        False,
        True,
        True,
        False,
        "Stateful settlement ledger holding confidential customer balances; must not be preempted and should not share a cluster with untrusted public crawlers.",
    ),
    (
        "Telemetry-Log-Archiver",
        False,
        False,
        False,
        False,
        False,
        "Stateless internal metrics compressor; CPU-only, tolerant of preemption, no regulated data.",
    ),
]


def make_nl_decision_id(workload: int, cluster: int) -> str:
    return f"w{workload}=c{cluster}"


def parse_nl_decision_id(decision_id: str) -> tuple[int, int]:
    left, right = decision_id.split("=")
    return int(left[1:]), int(right[1:])


def step_semantic_penalty(
    inst: HybridNLAllocInstance,
    workload_idx: int,
    cluster_idx: int,
    prior_assignments: dict[int, int],
) -> float:
    """Evaluate the incremental non-symbolic semantic rubric penalty of placing workload on cluster."""
    w = inst.workloads[workload_idx]
    c = inst.clusters[cluster_idx]
    pen = 0.0
    if w.requires_hipaa and not c.hipaa_compliant:
        pen += inst.hipaa_penalty
    if w.needs_low_jitter_gpu and not c.dedicated_gpu:
        pen += inst.jitter_penalty
    if w.stateful_critical and c.preemptible:
        pen += inst.preemption_penalty
    # Pairwise co-location risk: sensitive data colocated with untrusted public workload on same cluster
    for prev_w_idx, prev_c_idx in prior_assignments.items():
        if prev_c_idx != cluster_idx:
            continue
        prev_w = inst.workloads[prev_w_idx]
        if (w.sensitive_data and prev_w.untrusted_public) or (
            w.untrusted_public and prev_w.sensitive_data
        ):
            pen += inst.coloc_risk_penalty
    return pen


def total_semantic_penalty(inst: HybridNLAllocInstance, assignment: list[int]) -> float:
    """Exact total semantic rubric penalty of a complete assignment."""
    prior: dict[int, int] = {}
    tot = 0.0
    for w_idx, c_idx in enumerate(assignment):
        tot += step_semantic_penalty(inst, w_idx, c_idx, prior)
        prior[w_idx] = c_idx
    return tot


def solve_hybrid_nl_exact_cpsat(
    inst: HybridNLAllocInstance,
) -> tuple[float | None, list[int] | None]:
    """Offline exact ground-truth solver (CP-SAT) for calibration & test verification ONLY."""
    model = cp_model.CpModel()
    n = len(inst.workloads)
    m = len(inst.clusters)
    q_cnt = inst.num_resources

    x = [[model.NewBoolVar(f"x_{t}_{c}") for c in range(m)] for t in range(n)]
    for t in range(n):
        model.Add(sum(x[t][c] for c in range(m)) == 1)

    for c in range(m):
        for q in range(q_cnt):
            model.Add(
                sum(int(round(inst.demands[t][c][q])) * x[t][c] for t in range(n))
                <= int(round(inst.capacities[c][q]))
            )

    obj_terms = []
    for t in range(n):
        w = inst.workloads[t]
        for c in range(m):
            cl = inst.clusters[c]
            unit_cost = inst.infra_costs[t][c]
            if w.requires_hipaa and not cl.hipaa_compliant:
                unit_cost += inst.hipaa_penalty
            if w.needs_low_jitter_gpu and not cl.dedicated_gpu:
                unit_cost += inst.jitter_penalty
            if w.stateful_critical and cl.preemptible:
                unit_cost += inst.preemption_penalty
            obj_terms.append(int(round(unit_cost)) * x[t][c])

    # Pairwise co-location penalties
    for t1 in range(n):
        for t2 in range(t1 + 1, n):
            w1, w2 = inst.workloads[t1], inst.workloads[t2]
            if (w1.sensitive_data and w2.untrusted_public) or (
                w1.untrusted_public and w2.sensitive_data
            ):
                for c in range(m):
                    both = model.NewBoolVar(f"coloc_{t1}_{t2}_{c}")
                    model.Add(both >= x[t1][c] + x[t2][c] - 1)
                    obj_terms.append(int(round(inst.coloc_risk_penalty)) * both)

    model.Minimize(sum(obj_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, None

    assign = [next(c for c in range(m) if solver.Value(x[t][c]) == 1) for t in range(n)]
    infra = sum(inst.infra_costs[t][assign[t]] for t in range(n))
    sem = total_semantic_penalty(inst, assign)
    return float(infra + sem), assign


def generate_hybrid_nl_instance(
    instance_id: str,
    num_workloads: int = 8,
    capacity_tightness: float = 1.25,
    seed: int = 42,
) -> HybridNLAllocInstance:
    """Generate a guaranteed-feasible HybridNLAlloc instance with exact offline z*."""
    rng = random.Random(seed)
    clusters = [
        ClusterProfile(
            cluster_id=i,
            name=t[0],
            region=t[1],
            hipaa_compliant=t[2],
            dedicated_gpu=t[3],
            preemptible=t[4],
            isolated_tenant=t[5],
            description=t[6],
        )
        for i, t in enumerate(_CLUSTER_TEMPLATES)
    ]
    m = len(clusters)
    q_cnt = 2  # CPU, Memory

    for _ in range(50):
        # Sample workload profiles (with replacement if num_workloads > len(templates))
        idxs = [rng.randrange(len(_WORKLOAD_TEMPLATES)) for _ in range(num_workloads)]
        workloads = [
            WorkloadProfile(
                workload_id=i,
                name=f"{_WORKLOAD_TEMPLATES[k][0]}-{i}",
                requires_hipaa=_WORKLOAD_TEMPLATES[k][1],
                needs_low_jitter_gpu=_WORKLOAD_TEMPLATES[k][2],
                stateful_critical=_WORKLOAD_TEMPLATES[k][3],
                sensitive_data=_WORKLOAD_TEMPLATES[k][4],
                untrusted_public=_WORKLOAD_TEMPLATES[k][5],
                description=_WORKLOAD_TEMPLATES[k][6],
            )
            for i, k in enumerate(idxs)
        ]

        # Monetary infrastructure costs: compliant/GPU clusters are more expensive than spot/edge!
        base_cluster_cost = [38.0, 52.0, 16.0, 24.0]
        infra_costs = [
            [float(round(base_cluster_cost[c] + rng.randint(4, 24))) for c in range(m)]
            for _ in range(num_workloads)
        ]
        demands = [
            [[float(rng.randint(10, 30)) for _ in range(q_cnt)] for _ in range(m)]
            for _ in range(num_workloads)
        ]

        # Planted feasible assignment to guarantee capacity feasibility
        planted = [rng.randrange(m) for _ in range(num_workloads)]
        capacities: list[list[float]] = []
        for c in range(m):
            c_caps = []
            for q in range(q_cnt):
                used = sum(demands[t][c][q] for t in range(num_workloads) if planted[t] == c)
                floor_cap = max(used * capacity_tightness, 45.0)
                c_caps.append(float(int(round(floor_cap))))
            capacities.append(c_caps)

        inst = HybridNLAllocInstance(
            instance_id=instance_id,
            clusters=clusters,
            workloads=workloads,
            num_resources=q_cnt,
            infra_costs=infra_costs,
            demands=demands,
            capacities=capacities,
        )
        z_star, opt_assign = solve_hybrid_nl_exact_cpsat(inst)
        if z_star is not None and opt_assign is not None:
            inst.optimal_cost = z_star
            inst.optimal_assignment = opt_assign
            # Compute exact remaining semantic penalty at every prefix d = 0..N
            prior: dict[int, int] = {}
            step_sems: list[float] = []
            for t, c in enumerate(opt_assign):
                step_sems.append(step_semantic_penalty(inst, t, c, prior))
                prior[t] = c
            inst.optimal_sem_remaining = [
                sum(step_sems[d:]) for d in range(num_workloads + 1)
            ]
            return inst

    raise RuntimeError(f"Failed to generate HybridNLAlloc instance {instance_id}")


class HybridNLAllocProblem(SemanticCombinatorialProblem):
    """Suite D problem wrapper: combines infra cost + non-symbolic NL semantic rubric penalty."""

    def __init__(self, instance: HybridNLAllocInstance) -> None:
        self.instance = instance
        self.instance_id = instance.instance_id
        self.num_stages = len(instance.workloads)

    def describe_problem(self) -> str:
        inst = self.instance
        lines = [
            f"Deploy {self.num_stages} cloud workloads onto {len(inst.clusters)} clusters to "
            "MINIMIZE total monetary infrastructure cost PLUS hidden compliance/reliability/security risk penalties.",
            "Hard constraints: each workload must be placed on exactly one cluster without exceeding CPU/RAM capacities.",
            "Semantic policy guidance (prose only): avoid violating HIPAA compliance, GPU low-jitter needs, "
            "stateful preemption safety, and never co-locate sensitive data workloads with untrusted public scrapers.",
            "",
            "CLUSTERS (capacities and environment profiles):",
        ]
        for c in inst.clusters:
            caps = f"CPU={inst.capacities[c.cluster_id][0]:.0f}, RAM={inst.capacities[c.cluster_id][1]:.0f}"
            lines.append(f"  - c{c.cluster_id} ({c.name}, {caps}): {c.description}")

        lines.append("\nWORKLOADS (infra cost & CPU/RAM demand per cluster, plus prose profile):")
        for w in inst.workloads:
            opts = ", ".join(
                f"c{c.cluster_id}:${inst.infra_costs[w.workload_id][c.cluster_id]:.0f}"
                f"({inst.demands[w.workload_id][c.cluster_id][0]:.0f}/{inst.demands[w.workload_id][c.cluster_id][1]:.0f})"
                for c in inst.clusters
            )
            lines.append(f"  - w{w.workload_id} ({w.name}): {opts}")
            lines.append(f"    Profile: {w.description}")
        return "\n".join(lines)

    def _prior_map(self, state: PartialState) -> dict[int, int]:
        return dict(parse_nl_decision_id(d.decision_id) for d in state.decisions)

    def candidate_decisions(self, state: PartialState) -> list[Decision]:
        stage = state.depth
        if stage >= self.num_stages:
            return []
        inst = self.instance
        prior = self._prior_map(state)
        cands = []
        for c in inst.clusters:
            # Realized step cost = deterministic infra cost + realized semantic rubric penalty
            sem_pen = step_semantic_penalty(inst, stage, c.cluster_id, prior)
            total_step = inst.infra_costs[stage][c.cluster_id] + sem_pen
            cands.append(
                Decision(
                    stage=stage,
                    decision_id=make_nl_decision_id(stage, c.cluster_id),
                    label=f"{inst.workloads[stage].name} -> {c.name}",
                    cost=total_step,
                    metadata=(
                        ("workload", stage),
                        ("cluster", c.cluster_id),
                        ("infra_cost", inst.infra_costs[stage][c.cluster_id]),
                        ("sem_pen", sem_pen),
                    ),
                )
            )
        return cands

    def check_semantic(self, state: PartialState) -> tuple[bool, frozenset[str] | None, str]:
        # All semantic policies are soft-risk penalties in Suite D; hard feasibility is capacity-based.
        return True, None, ""

    def is_complete(self, state: PartialState) -> bool:
        return state.depth == self.num_stages

    def evaluate_complete(
        self, state: PartialState
    ) -> tuple[bool, float, frozenset[str] | None, str]:
        if not self.is_complete(state):
            return False, float("inf"), None, "incomplete"
        inst = self.instance
        assigned = self._prior_map(state)
        for c in range(len(inst.clusters)):
            for q in range(inst.num_resources):
                used = sum(inst.demands[t][c][q] for t, cl in assigned.items() if cl == c)
                if used > inst.capacities[c][q] + 1e-6:
                    return False, float("inf"), state.decision_ids, f"cap_exceeded_c{c}_q{q}"
        return True, state.prefix_cost, None, "feasible"


class HybridNLQuantitativeLPOracle(DualOracle):
    """Exact quantitative-only HiGHS LP oracle for Suite D (ignores non-symbolic semantic costs).

    Always 100% admissible because semantic penalties are non-negative (h_sem >= 0),
    so g(P_v) + h_infra_LP(P_v) <= g(P_v) + h_infra*(P_v) + h_sem*(P_v) = z*(P_v).
    """

    def __init__(self, instance: HybridNLAllocInstance) -> None:
        self.instance = instance
        self.n = len(instance.workloads)
        self.m = len(instance.clusters)
        self.q = instance.num_resources

        self._h = highspy.Highs()
        self._h.setOptionValue("output_flag", False)
        self._h.setOptionValue("threads", 1)
        self._h.setOptionValue("presolve", "on")

        num_vars = self.n * self.m
        costs = [instance.infra_costs[t][c] for t in range(self.n) for c in range(self.m)]
        self._h.addVars(num_vars, [0.0] * num_vars, [1.0] * num_vars)
        self._h.changeColsCost(num_vars, list(range(num_vars)), costs)

        for t in range(self.n):
            self._h.addRow(1.0, 1.0, self.m, [t * self.m + c for c in range(self.m)], [1.0] * self.m)

        for c in range(self.m):
            for q in range(self.q):
                idxs = [t * self.m + c for t in range(self.n)]
                vals = [instance.demands[t][c][q] for t in range(self.n)]
                self._h.addRow(-highspy.kHighsInf, instance.capacities[c][q], self.n, idxs, vals)

    def bound(self, state: PartialState) -> BoundResult:
        fixed: dict[int, int] = {}
        realized_infra = 0.0
        for d in state.decisions:
            t, c = parse_nl_decision_id(d.decision_id)
            fixed[t] = c
            realized_infra += self.instance.infra_costs[t][c]

        num_vars = self.n * self.m
        lowers = [0.0] * num_vars
        uppers = [1.0] * num_vars
        for t, chosen_c in fixed.items():
            for c in range(self.m):
                idx = t * self.m + c
                lowers[idx] = 1.0 if c == chosen_c else 0.0
                uppers[idx] = 1.0 if c == chosen_c else 0.0

        self._h.changeColsBounds(num_vars, list(range(num_vars)), lowers, uppers)
        self._h.run()
        status = self._h.getModelStatus()
        if status == highspy.HighsModelStatus.kInfeasible:
            return BoundResult(feasible=False, lower_bound=float("inf"), reason="lp_infeasible")
        if status != highspy.HighsModelStatus.kOptimal:
            return BoundResult(feasible=True, lower_bound=state.prefix_cost)

        lp_total_infra = float(self._h.getObjectiveValue())
        rem_infra_lb = max(0.0, lp_total_infra - realized_infra)
        # state.prefix_cost already includes realized_infra + realized_sem_penalty!
        return BoundResult(
            feasible=True,
            lower_bound=state.prefix_cost + rem_infra_lb,
        )


def make_surrogate_semantic_estimator(
    instance: HybridNLAllocInstance,
    noise_std: float = 8.0,
    seed: int = 123,
):
    """Build a realistic noisy heuristic estimator h_hat_sem(P_v) for remaining semantic risk.

    Models a lightweight neural/LLM value head that estimates remaining semantic risk for unplaced
    workloads by summing per-workload minimum feasible semantic risk + Gaussian estimation noise
    (deterministic per (instance, state) key).
    """
    n = len(instance.workloads)
    m = len(instance.clusters)

    def estimate(state: PartialState) -> float:
        fixed = dict(parse_nl_decision_id(d.decision_id) for d in state.decisions)
        if len(fixed) >= n:
            return 0.0
        # Compute remaining capacity per cluster
        rem_cap = [
            [
                instance.capacities[c][q]
                - sum(instance.demands[t][c][q] for t, cl in fixed.items() if cl == c)
                for q in range(instance.num_resources)
            ]
            for c in range(m)
        ]
        est = 0.0
        for t in range(n):
            if t in fixed:
                continue
            # Minimum semantic penalty among clusters that still have room for workload t alone
            feas_pens = []
            for c in range(m):
                if all(instance.demands[t][c][q] <= rem_cap[c][q] + 1e-6 for q in range(instance.num_resources)):
                    feas_pens.append(step_semantic_penalty(instance, t, c, fixed))
            if feas_pens:
                est += min(feas_pens)
        # Deterministic per-state neural estimation noise (simulating PRM/LLM residual head)
        state_rng = random.Random(hash((seed, instance.instance_id, state.decision_ids)))
        return max(0.0, est + state_rng.gauss(0.0, noise_std))

    return estimate
