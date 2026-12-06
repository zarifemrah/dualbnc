"""Suite B: Google NATURAL PLAN (Trip Planning) Loader, Verifier, and HiGHS LP Dual Oracle.

Loads official instances from data/natural_plan/trip_planning.json (google-deepmind/natural-plan),
parses cities, stay durations, directed/undirected flights, and hard day-window constraints,
and optionally augments flights with deterministic costs for Min-Cost Time-Windowed Trip Planning.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import highspy
from ortools.sat.python import cp_model

from src.core.problem import Decision, PartialState, SemanticCombinatorialProblem
from src.oracles.base import BoundResult, DualOracle


@dataclass
class TripPlanningInstance:
    """Parsed NATURAL PLAN Trip Planning instance (with optional flight costs)."""

    instance_id: str
    cities: list[str]
    durations: dict[str, int]
    total_days: int
    flights: dict[str, set[str]]  # directed adjacency: u -> {v, ...}
    flight_costs: dict[tuple[str, str], float]  # (u, v) -> cost >= 0
    windows: dict[str, tuple[int, int]]  # city -> (req_start_day, req_end_day)
    prompt_0shot: str
    golden_order: list[str]
    optimal_cost: float | None = None
    optimal_order: list[str] | None = None


def _deterministic_flight_cost(u: str, v: str, instance_id: str) -> float:
    """Deterministic realistic European flight cost ($60-$340) per directed edge."""
    h = hashlib.sha256(f"{instance_id}:{u}->{v}".encode()).digest()
    val = int.from_bytes(h[:2], "big")
    return float(60 + (val % 281))


def parse_trip_planning_entry(
    key: str,
    entry: dict,
    costed: bool = True,
) -> TripPlanningInstance:
    """Parse one entry from google-deepmind/natural-plan/data/trip_planning.json."""
    golden_cities = entry["cities"].split("**")
    golden_durs = [int(x) for x in entry["durations"].split("**")]
    durations = dict(zip(golden_cities, golden_durs, strict=True))
    cities = sorted(golden_cities)
    total_days = sum(golden_durs) - (len(golden_cities) - 1)
    prompt = entry["prompt_0shot"]

    # Parse flight list from prompt
    flights: dict[str, set[str]] = {c: set() for c in cities}
    flight_section_match = re.search(
        r"Here are the cities that have direct flights:\s*\n([^\n]+)",
        prompt,
    )
    if not flight_section_match:
        raise ValueError(f"Could not find flight list in {key}")
    flight_line = flight_section_match.group(1).strip().rstrip(".")
    for raw_part in flight_line.split(","):
        part = raw_part.strip()
        if not part:
            continue
        m_dir = re.match(r"^from\s+(.+?)\s+to\s+(.+)$", part, flags=re.IGNORECASE)
        if m_dir:
            u, v = m_dir.group(1).strip(), m_dir.group(2).strip()
            if u in flights and v in flights:
                flights[u].add(v)
            continue
        m_bi = re.match(r"^(.+?)\s+and\s+(.+)$", part, flags=re.IGNORECASE)
        if m_bi:
            u, v = m_bi.group(1).strip(), m_bi.group(2).strip()
            if u in flights and v in flights:
                flights[u].add(v)
                flights[v].add(u)
            continue

    # Parse day-window constraints from sentences in prompt
    windows: dict[str, tuple[int, int]] = {}
    # Pattern 1: "... in <City> between day A and day B"
    for m in re.finditer(
        r"in\s+([A-Z][A-Za-z\s\-]+?)\s+between\s+day\s+(\d+)\s+and\s+day\s+(\d+)",
        prompt,
    ):
        city, a, b = m.group(1).strip(), int(m.group(2)), int(m.group(3))
        if city in durations:
            windows[city] = (a, b)
    # Pattern 2: "From day A to day B, ... in <City>"
    for m in re.finditer(
        r"From\s+day\s+(\d+)\s+to\s+day\s+(\d+)[^.]*?in\s+([A-Z][A-Za-z\s\-]+?)\.",
        prompt,
    ):
        a, b, city = int(m.group(1)), int(m.group(2)), m.group(3).strip()
        if city in durations:
            windows[city] = (a, b)
    # Pattern 3: "Between day A and day B, ... in <City>"
    for m in re.finditer(
        r"Between\s+day\s+(\d+)\s+and\s+day\s+(\d+)[^.]*?in\s+([A-Z][A-Za-z\s\-]+?)\.",
        prompt,
    ):
        a, b, city = int(m.group(1)), int(m.group(2)), m.group(3).strip()
        if city in durations:
            windows[city] = (a, b)

    flight_costs: dict[tuple[str, str], float] = {}
    for u, nbrs in flights.items():
        for v in nbrs:
            flight_costs[(u, v)] = _deterministic_flight_cost(u, v, key) if costed else 0.0

    return TripPlanningInstance(
        instance_id=key,
        cities=cities,
        durations=durations,
        total_days=total_days,
        flights=flights,
        flight_costs=flight_costs,
        windows=windows,
        prompt_0shot=prompt,
        golden_order=golden_cities,
    )


def solve_trip_exact_cpsat(
    instance: TripPlanningInstance,
) -> tuple[float | None, list[str] | None]:
    """Offline exact CP-SAT solver for Min-Cost Time-Windowed Trip Planning (verification only)."""
    n = len(instance.cities)
    cities = instance.cities
    model = cp_model.CpModel()

    # pos[k][i] = 1 iff city i is visited at step k (0..n-1)
    pos = [[model.new_bool_var(f"pos_{k}_{i}") for i in range(n)] for k in range(n)]
    for k in range(n):
        model.add_exactly_one(pos[k])
    for i in range(n):
        model.add_exactly_one(pos[k][i] for k in range(n))

    # Start day of step k
    start_day = [model.new_int_var(1, instance.total_days, f"start_{k}") for k in range(n)]
    model.add(start_day[0] == 1)
    for k in range(n - 1):
        dur_k = sum((instance.durations[cities[i]] - 1) * pos[k][i] for i in range(n))
        model.add(start_day[k + 1] == start_day[k] + dur_k)

    # Time-window constraints: if pos[k][i] == 1, start_day[k] <= a and start_day[k] + dur - 1 >= b
    for i, c in enumerate(cities):
        if c in instance.windows:
            a, b = instance.windows[c]
            dur = instance.durations[c]
            for k in range(n):
                model.add(start_day[k] <= a).only_enforce_if(pos[k][i])
                model.add(start_day[k] + dur - 1 >= b).only_enforce_if(pos[k][i])

    # Flight transitions & costs
    edge_vars = []
    edge_costs = []
    for k in range(n - 1):
        for i, u in enumerate(cities):
            for j, v in enumerate(cities):
                if i == j:
                    continue
                if v not in instance.flights[u]:
                    model.add(pos[k][i] + pos[k + 1][j] <= 1)
                else:
                    e = model.new_bool_var(f"e_{k}_{i}_{j}")
                    model.add(e <= pos[k][i])
                    model.add(e <= pos[k + 1][j])
                    model.add(e >= pos[k][i] + pos[k + 1][j] - 1)
                    edge_vars.append(e)
                    edge_costs.append(round(instance.flight_costs[(u, v)] * 100))

    model.minimize(sum(c * e for c, e in zip(edge_costs, edge_vars, strict=True)))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    status = solver.solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        order = [cities[next(i for i in range(n) if solver.value(pos[k][i]) == 1)] for k in range(n)]
        cost = sum(instance.flight_costs[(order[k], order[k + 1])] for k in range(n - 1))
        return cost, order
    return None, None


def load_natural_plan_trip(
    json_path: str | Path = "data/natural_plan/trip_planning.json",
    num_cities: int = 6,
    limit: int = 20,
    costed: bool = True,
    solve_exact: bool = True,
) -> list[TripPlanningInstance]:
    """Load `limit` official NATURAL PLAN Trip Planning instances for `num_cities`."""
    data = json.loads(Path(json_path).read_text())
    instances: list[TripPlanningInstance] = []
    for key, entry in data.items():
        if int(entry["num_cities"]) != num_cities:
            continue
        inst = parse_trip_planning_entry(key, entry, costed=costed)
        if solve_exact:
            opt_cost, opt_order = solve_trip_exact_cpsat(inst)
            inst.optimal_cost = opt_cost
            inst.optimal_order = opt_order
        instances.append(inst)
        if len(instances) >= limit:
            break
    return instances


def make_trip_decision_id(stage: int, city: str) -> str:
    return f"s{stage}={city}"


def parse_trip_decision_id(decision_id: str) -> tuple[int, str]:
    left, right = decision_id.split("=", 1)
    return int(left[1:]), right


class TripPlanningProblem(SemanticCombinatorialProblem):
    """NATURAL PLAN Trip Planning wrapped as a SemanticCombinatorialProblem."""

    def __init__(self, instance: TripPlanningInstance) -> None:
        self.instance = instance
        self.instance_id = instance.instance_id
        self.num_stages = len(instance.cities)

    def describe_problem(self) -> str:
        inst = self.instance
        lines = [inst.prompt_0shot]
        if any(c > 0 for c in inst.flight_costs.values()):
            lines.append("\nFLIGHT COSTS (MINIMIZE TOTAL FLIGHT COST):")
            for u in inst.cities:
                edges = ", ".join(
                    f"{u}->{v}: ${inst.flight_costs[(u, v)]:.0f}"
                    for v in sorted(inst.flights[u])
                )
                if edges:
                    lines.append(f"  - {edges}")
        return "\n".join(lines)

    def _current_schedule(self, state: PartialState) -> tuple[list[str], int]:
        """Return (visited_cities_in_order, current_day_at_end_of_last_city)."""
        visited = [parse_trip_decision_id(d.decision_id)[1] for d in state.decisions]
        if not visited:
            return [], 1
        day = 1
        for c in visited:
            day += self.instance.durations[c] - 1
        return visited, day

    def candidate_decisions(self, state: PartialState) -> list[Decision]:
        stage = state.depth
        if stage >= self.num_stages:
            return []
        visited, _ = self._current_schedule(state)
        visited_set = set(visited)
        inst = self.instance

        cands: list[Decision] = []
        if stage == 0:
            for city in inst.cities:
                cands.append(
                    Decision(
                        stage=0,
                        decision_id=make_trip_decision_id(0, city),
                        label=f"Start at {city} ({inst.durations[city]}d)",
                        cost=0.0,
                        metadata=(("city", city),),
                    )
                )
        else:
            prev_city = visited[-1]
            for city in sorted(inst.flights[prev_city]):
                if city in visited_set:
                    continue
                fcost = inst.flight_costs[(prev_city, city)]
                cands.append(
                    Decision(
                        stage=stage,
                        decision_id=make_trip_decision_id(stage, city),
                        label=f"Fly {prev_city}->{city} ({inst.durations[city]}d, ${fcost:.0f})",
                        cost=fcost,
                        metadata=(("city", city),),
                    )
                )
        return cands

    def check_semantic(self, state: PartialState) -> tuple[bool, frozenset[str] | None, str]:
        """Check exact time-window satisfaction for visited cities and direct-flight validity."""
        if not state.decisions:
            return True, None, ""
        inst = self.instance
        day = 1
        visited: list[str] = []
        for idx, d in enumerate(state.decisions):
            _, city = parse_trip_decision_id(d.decision_id)
            if idx > 0 and city not in inst.flights[visited[-1]]:
                core = frozenset({state.decisions[idx - 1].decision_id, d.decision_id})
                return False, core, f"No direct flight from {visited[-1]} to {city}"
            start_d = day
            end_d = start_d + inst.durations[city] - 1
            if city in inst.windows:
                req_a, req_b = inst.windows[city]
                if not (start_d <= req_a and end_d >= req_b):
                    # Prefix up to idx caused arrival day mismatch for `city`
                    core = frozenset(x.decision_id for x in state.decisions[: idx + 1])
                    return (
                        False,
                        core,
                        f"{city} visited Day {start_d}-{end_d}, violates window Day {req_a}-{req_b}",
                    )
            visited.append(city)
            day = end_d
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
        visited, _ = self._current_schedule(state)
        if len(set(visited)) != self.num_stages:
            return False, float("inf"), state.decision_ids, "duplicate city"
        return True, state.prefix_cost, None, "feasible"

    def state_signature(self, state: PartialState) -> tuple[frozenset[str], str] | None:
        """Residual-equivalence signature (visited_set, last_city) satisfying Assumption (A6)."""
        if not state.decisions:
            return None
        visited = [parse_trip_decision_id(d.decision_id)[1] for d in state.decisions]
        return (frozenset(visited), visited[-1])


class TripPlanningHiGHSOracle(DualOracle):
    """Admissible Time-Window + Graph Reachability + Assignment LP Dual Oracle for Trip Planning.

    For any partial route P_v ending at city u_cur on day t_cur with unvisited cities U:
    1. Exact Time-Window Feasibility Check: any w in U with window [a_w, b_w] must have
       t_cur <= a_w (cannot travel backward in time!), and if w is not reachable immediately
       on day t_cur, earliest arrival is t_cur + min_{x in U\{w}} (d_x - 1).
    2. Exact Directed Reachability Check: every w in U must be reachable from u_cur in
       the directed subgraph induced by {u_cur} U U.
    3. Exact HiGHS Assignment / Path-Cover LP Relaxation:
       min sum c_{i,j} e_{i,j} s.t. out_deg(u_cur)=1, in_deg(j)=1 for j in U,
       out_deg(i)=1 for i in U (including 1 dummy sink edge), with invalid immediate
       transitions to time-windowed cities zeroed out.
    """

    def __init__(self, instance: TripPlanningInstance) -> None:
        self.instance = instance

    def bound(self, state: PartialState) -> BoundResult:
        t0 = time.perf_counter()
        inst = self.instance

        visited = [parse_trip_decision_id(d.decision_id)[1] for d in state.decisions]
        visited_set = set(visited)
        unvisited = [c for c in inst.cities if c not in visited_set]

        if not unvisited:
            return BoundResult(
                feasible=True,
                lower_bound=state.prefix_cost,
                solve_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Current day at end of last visited city
        if visited:
            t_cur = 1
            for c in visited:
                t_cur += inst.durations[c] - 1
            u_cur = visited[-1]
        else:
            t_cur = 1
            u_cur = None

        # 1. Exact Time-Window Forward Feasibility Check on unvisited cities
        for w in unvisited:
            if w in inst.windows:
                req_a, req_b = inst.windows[w]
                if t_cur > req_a:
                    return BoundResult(
                        feasible=False,
                        lower_bound=float("inf"),
                        solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                        reason=f"missed_window_{w}",
                    )
                # Check if w can be visited at t_cur OR after at least one other unvisited city
                can_visit_now = (
                    (u_cur is None or w in inst.flights[u_cur])
                    and (t_cur <= req_a)
                    and (t_cur + inst.durations[w] - 1 >= req_b)
                )
                if not can_visit_now:
                    other_durs = [inst.durations[x] - 1 for x in unvisited if x != w]
                    if not other_durs or (t_cur + min(other_durs) > req_a):
                        return BoundResult(
                            feasible=False,
                            lower_bound=float("inf"),
                            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                            reason=f"unreachable_window_{w}",
                        )

        # 2. Exact Directed Reachability Check from u_cur in subgraph ({u_cur} U unvisited)
        unvisited_set = set(unvisited)
        if u_cur is not None:
            seen = {u_cur}
            q = deque([u_cur])
            while q:
                curr = q.popleft()
                for nxt in inst.flights[curr]:
                    if nxt in unvisited_set and nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
            if len(seen) - 1 < len(unvisited):
                return BoundResult(
                    feasible=False,
                    lower_bound=float("inf"),
                    solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                    reason="disconnected_unvisited",
                )

        # 3. HiGHS Assignment / Path-Cover LP Relaxation over remaining cities
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)

        # Build edge list:
        # - If u_cur is None (root): dummy START -> v (cost 0) for each v in unvisited
        #   (filtered by whether v can start on Day 1 without violating its window!)
        # - If u_cur is set: u_cur -> v for v in flights[u_cur] & unvisited_set
        #   (filtered by whether visiting v at t_cur satisfies v's window!)
        # - Internal edges: i -> j for i, j in unvisited, i != j, j in flights[i]
        # - Sink edges: i -> SINK (cost 0) for i in unvisited
        edges: list[tuple[str, str, float]] = []
        edge_to_next_decision: dict[int, str] = {}
        next_stage = state.depth

        if u_cur is None:
            for v in unvisited:
                if v in inst.windows:
                    req_a, req_b = inst.windows[v]
                    if not (1 <= req_a and inst.durations[v] >= req_b):
                        continue
                idx = len(edges)
                edges.append(("__START__", v, 0.0))
                edge_to_next_decision[idx] = make_trip_decision_id(0, v)
        else:
            for v in unvisited:
                if v not in inst.flights[u_cur]:
                    continue
                if v in inst.windows:
                    req_a, req_b = inst.windows[v]
                    if not (t_cur <= req_a and t_cur + inst.durations[v] - 1 >= req_b):
                        continue
                idx = len(edges)
                edges.append((u_cur, v, inst.flight_costs[(u_cur, v)]))
                edge_to_next_decision[idx] = make_trip_decision_id(next_stage, v)

        for i in unvisited:
            for j in unvisited:
                if i != j and j in inst.flights[i]:
                    edges.append((i, j, inst.flight_costs[(i, j)]))
            # Sink edge (last city in tour)
            edges.append((i, "__SINK__", 0.0))

        num_vars = len(edges)
        if num_vars == 0:
            return BoundResult(
                feasible=False,
                lower_bound=float("inf"),
                solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                reason="no_valid_edges",
            )

        h.addVars(num_vars, [0.0] * num_vars, [1.0] * num_vars)
        h.changeColsCost(num_vars, list(range(num_vars)), [e[2] for e in edges])

        start_node = "__START__" if u_cur is None else u_cur
        out_edges: dict[str, list[int]] = {c: [] for c in unvisited}
        out_edges[start_node] = []
        in_edges: dict[str, list[int]] = {c: [] for c in unvisited}
        in_edges["__SINK__"] = []

        for idx, (u, v, _) in enumerate(edges):
            out_edges[u].append(idx)
            in_edges[v].append(idx)

        # Out-degree == 1 for start_node and every unvisited city
        for node, idxs in out_edges.items():
            if not idxs:
                return BoundResult(
                    feasible=False,
                    lower_bound=float("inf"),
                    solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                    reason=f"dead_end_{node}",
                )
            h.addRow(1.0, 1.0, len(idxs), idxs, [1.0] * len(idxs))

        # In-degree == 1 for every unvisited city and __SINK__
        for node, idxs in in_edges.items():
            if not idxs:
                return BoundResult(
                    feasible=False,
                    lower_bound=float("inf"),
                    solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                    reason=f"unreachable_in_{node}",
                )
            h.addRow(1.0, 1.0, len(idxs), idxs, [1.0] * len(idxs))

        h.run()
        status = h.getModelStatus()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if status == highspy.HighsModelStatus.kInfeasible:
            return BoundResult(
                feasible=False,
                lower_bound=float("inf"),
                solve_time_ms=elapsed_ms,
                reason="assignment_lp_infeasible",
            )
        if status != highspy.HighsModelStatus.kOptimal:
            return BoundResult(
                feasible=True,
                lower_bound=state.prefix_cost,
                solve_time_ms=elapsed_ms,
                reason=f"lp_status_{status}",
            )

        obj = float(h.getObjectiveValue())
        sol = h.getSolution()
        reduced_costs: dict[str, float] = {}
        for idx, did in edge_to_next_decision.items():
            if sol.col_value[idx] <= 1e-7 and sol.col_dual[idx] > 1e-6:
                reduced_costs[did] = float(sol.col_dual[idx])

        return BoundResult(
            feasible=True,
            lower_bound=state.prefix_cost + obj,
            reduced_costs=reduced_costs,
            solve_time_ms=elapsed_ms,
        )

    def extract_feasibility_core(
        self, state: PartialState, bound_result: BoundResult
    ) -> frozenset[str] | None:
        """For sequential routing, the full ordered prefix is sound without dropping mid-path steps."""
        return state.decision_ids if state.decisions else None

    def extract_optimality_core(
        self,
        state: PartialState,
        z_inc: float,
        bound_result: BoundResult,
        eps: float = 1e-6,
    ) -> tuple[frozenset[str], float] | None:
        """For sequential routing, certify the full ordered prefix bound safely."""
        if not state.decisions or bound_result.lower_bound < z_inc - eps:
            return None
        return state.decision_ids, bound_result.lower_bound
