"""Suite B Expansion: Google NATURAL PLAN (Meeting Planning) + Time-Budget LP Dual Oracle.

Loads official instances from data/natural_plan/meeting_planning.json, formulates
maximizing friends met as minimizing missed friends (z = N - met), and provides a
provably admissible Multi-Deadline Time-Budget Knapsack LP Dual Oracle in HiGHS.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import highspy

from src.core.problem import Decision, PartialState, SemanticCombinatorialProblem
from src.oracles.base import BoundResult, DualOracle

DONE_TOKEN = "__DONE__"


@dataclass(frozen=True)
class FriendConstraint:
    name: str
    location: str
    window_start: int  # minutes from midnight
    window_end: int  # minutes from midnight
    duration: int  # minutes


@dataclass
class MeetingPlanningInstance:
    instance_id: str
    start_location: str
    start_time: int  # minutes from midnight
    friends: list[FriendConstraint]
    dist_matrix: dict[str, dict[str, int]]
    prompt_0shot: str
    optimal_missed: int | None = None
    optimal_met: int | None = None


def _parse_time_to_min(t_str: str) -> int:
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*(AM|PM)\s*$", t_str, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Unrecognized time string: {t_str!r}")
    hour = int(m.group(1))
    minute = int(m.group(2))
    ampm = m.group(3).upper()
    if ampm == "AM":
        hour = 0 if hour == 12 else hour
    else:
        hour = 12 if hour == 12 else hour + 12
    return hour * 60 + minute


def parse_meeting_entry(key: str, entry: dict) -> MeetingPlanningInstance:
    constraints = entry["constraints"]
    start_loc, start_t_str = constraints[0]
    start_time = _parse_time_to_min(start_t_str)

    friends: list[FriendConstraint] = []
    for name, loc, win_str, dur in constraints[1:]:
        parts = win_str.split(" to ")
        w_start = _parse_time_to_min(parts[0])
        w_end = _parse_time_to_min(parts[1])
        friends.append(
            FriendConstraint(
                name=name,
                location=loc,
                window_start=w_start,
                window_end=w_end,
                duration=int(dur),
            )
        )

    return MeetingPlanningInstance(
        instance_id=key,
        start_location=start_loc,
        start_time=start_time,
        friends=friends,
        dist_matrix=entry["dist_matrix"],
        prompt_0shot=entry["prompt_0shot"],
    )


def solve_meeting_exact_dp(inst: MeetingPlanningInstance) -> int:
    """Offline exact DP/branch-and-bound solver returning minimum missed friends (N - max_met)."""
    n = len(inst.friends)
    best_met = 0
    # Memoize earliest achievable end_time for (visited_mask, last_idx)
    best_time: dict[tuple[int, int], int] = {}

    def dfs(mask: int, cur_idx: int, cur_loc: str, cur_t: int, met: int) -> None:
        nonlocal best_met
        if met > best_met:
            best_met = met
        if met + (n - met) <= best_met:
            return
        state_key = (mask, cur_idx)
        if cur_t >= best_time.get(state_key, 10**9):
            return
        best_time[state_key] = cur_t

        # Count reachable friends for fast upper bound
        reachable = []
        for i, f in enumerate(inst.friends):
            if mask & (1 << i):
                continue
            travel = inst.dist_matrix[cur_loc].get(f.location, 0) if cur_loc != f.location else 0
            start = max(cur_t + travel, f.window_start)
            end = start + f.duration
            if end <= f.window_end:
                reachable.append((end, i, f))
        if met + len(reachable) <= best_met:
            return
        reachable.sort(key=lambda x: x[0])
        for end, i, f in reachable:
            dfs(mask | (1 << i), i, f.location, end, met + 1)

    dfs(0, -1, inst.start_location, inst.start_time, 0)
    return n - best_met


def load_natural_plan_meeting(
    json_path: str | Path = "data/natural_plan/meeting_planning.json",
    num_people: int = 8,
    limit: int = 30,
    solve_exact: bool = True,
) -> list[MeetingPlanningInstance]:
    data = json.loads(Path(json_path).read_text())
    out: list[MeetingPlanningInstance] = []
    for key, entry in data.items():
        if int(entry["num_people"]) != num_people:
            continue
        inst = parse_meeting_entry(key, entry)
        if solve_exact:
            opt_missed = solve_meeting_exact_dp(inst)
            inst.optimal_missed = opt_missed
            inst.optimal_met = len(inst.friends) - opt_missed
        out.append(inst)
        if len(out) >= limit:
            break
    return out


def make_meeting_decision_id(stage: int, friend_name: str) -> str:
    return f"s{stage}={friend_name}"


def parse_meeting_decision_id(decision_id: str) -> tuple[int, str]:
    left, right = decision_id.split("=", 1)
    return int(left[1:]), right


class MeetingPlanningProblem(SemanticCombinatorialProblem):
    """NATURAL PLAN Meeting Planning: minimize missed friends (= N - met)."""

    def __init__(self, instance: MeetingPlanningInstance) -> None:
        self.instance = instance
        self.instance_id = instance.instance_id
        self.num_stages = len(instance.friends) + 1
        self._friend_map = {f.name: f for f in instance.friends}

    def describe_problem(self) -> str:
        return self.instance.prompt_0shot

    def trace_state(self, state: PartialState) -> tuple[str, int, set[str], bool]:
        """Return (cur_loc, cur_time, met_names, is_done)."""
        cur_loc = self.instance.start_location
        cur_t = self.instance.start_time
        met: set[str] = set()
        for d in state.decisions:
            _, name = parse_meeting_decision_id(d.decision_id)
            if name == DONE_TOKEN:
                return cur_loc, cur_t, met, True
            f = self._friend_map[name]
            travel = self.instance.dist_matrix[cur_loc].get(f.location, 0) if cur_loc != f.location else 0
            start = max(cur_t + travel, f.window_start)
            cur_t = start + f.duration
            cur_loc = f.location
            met.add(name)
        return cur_loc, cur_t, met, False

    def candidate_decisions(self, state: PartialState) -> list[Decision]:
        cur_loc, cur_t, met, is_done = self.trace_state(state)
        if is_done:
            return []
        stage = state.depth
        cands: list[Decision] = []
        for f in self.instance.friends:
            if f.name in met:
                continue
            travel = self.instance.dist_matrix[cur_loc].get(f.location, 0) if cur_loc != f.location else 0
            start = max(cur_t + travel, f.window_start)
            end = start + f.duration
            if end <= f.window_end:
                cands.append(
                    Decision(
                        stage=stage,
                        decision_id=make_meeting_decision_id(stage, f.name),
                        label=f"Meet {f.name} at {f.location} ({start}-{end})",
                        cost=0.0,
                    )
                )
        # Always allow stopping early (only option if no friend is reachable!)
        rem_missed = float(len(self.instance.friends) - len(met))
        cands.append(
            Decision(
                stage=stage,
                decision_id=make_meeting_decision_id(stage, DONE_TOKEN),
                label=f"Finish schedule (miss {int(rem_missed)} remaining)",
                cost=rem_missed,
            )
        )
        return cands

    def check_semantic(self, state: PartialState) -> tuple[bool, frozenset[str] | None, str]:
        cur_loc = self.instance.start_location
        cur_t = self.instance.start_time
        met: set[str] = set()
        for d in state.decisions:
            _, name = parse_meeting_decision_id(d.decision_id)
            if name == DONE_TOKEN:
                break
            if name in met:
                return False, state.decision_ids, f"Duplicate friend {name}"
            f = self._friend_map[name]
            travel = self.instance.dist_matrix[cur_loc].get(f.location, 0) if cur_loc != f.location else 0
            start = max(cur_t + travel, f.window_start)
            end = start + f.duration
            if end > f.window_end:
                return False, state.decision_ids, f"Missed window for {name}"
            cur_t = end
            cur_loc = f.location
            met.add(name)
        return True, None, ""

    def is_complete(self, state: PartialState) -> bool:
        _, _, met, is_done = self.trace_state(state)
        return is_done or len(met) == len(self.instance.friends)

    def evaluate_complete(
        self, state: PartialState
    ) -> tuple[bool, float, frozenset[str] | None, str]:
        if not self.is_complete(state):
            return False, float("inf"), None, "incomplete"
        sem_ok, core, reason = self.check_semantic(state)
        if not sem_ok:
            return False, float("inf"), core, reason
        _, _, met, _ = self.trace_state(state)
        missed = float(len(self.instance.friends) - len(met))
        return True, missed, None, "feasible"

    def state_signature(self, state: PartialState) -> tuple[frozenset[str], str, int, bool] | None:
        if not state.decisions:
            return None
        cur_loc, cur_t, met, is_done = self.trace_state(state)
        return (frozenset(met), cur_loc, cur_t, is_done)


class MeetingPlanningHiGHSOracle(DualOracle):
    """Provably Admissible Multi-Deadline Time-Budget Knapsack LP Dual Oracle in HiGHS.

    Given current (cur_loc, cur_t, met):
      - Let R be the set of unvisited friends individually reachable from (cur_loc, cur_t).
      - Every friend in U \ R is provably unvisitable.
      - For every f in R, let t_min_in(f) be the minimum travel time into loc[f] from
        {cur_loc} U {loc[g] : g in R \ {f}}.
      - Solve LP: max sum_{f in R} x_f  s.t. x_f in [0, 1] and
        for every deadline D in {b_f : f in R}:
            sum_{f in R : b_f <= D} (dur_f + t_min_in(f)) * x_f <= D - cur_t.
      - Admissible upper bound on additional friends met: floor(LP_opt + 1e-6).
      - Admissible lower bound on missed friends: |U| - floor(LP_opt + 1e-6).
    """

    def __init__(self, instance: MeetingPlanningInstance) -> None:
        self.instance = instance
        self._problem = MeetingPlanningProblem(instance)

    def bound(self, state: PartialState) -> BoundResult:
        t0 = time.perf_counter()
        cur_loc, cur_t, met, is_done = self._problem.trace_state(state)
        n_total = len(self.instance.friends)
        unvisited = [f for f in self.instance.friends if f.name not in met]

        if is_done or not unvisited:
            missed = float(n_total - len(met))
            return BoundResult(
                feasible=True,
                lower_bound=missed,
                solve_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 1. Identify individually reachable friends R
        reachable: list[FriendConstraint] = []
        for f in unvisited:
            travel = (
                self.instance.dist_matrix[cur_loc].get(f.location, 0)
                if cur_loc != f.location
                else 0
            )
            start = max(cur_t + travel, f.window_start)
            if start + f.duration <= f.window_end:
                reachable.append(f)

        if not reachable:
            return BoundResult(
                feasible=True,
                lower_bound=float(len(unvisited)),
                solve_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 2. Compute admissible minimum incoming travel time t_min_in(f) for each f in R
        k = len(reachable)
        weights: list[float] = []
        for i, f in enumerate(reachable):
            src_locs = [cur_loc] + [reachable[j].location for j in range(k) if j != i]
            t_in = min(
                (self.instance.dist_matrix[s].get(f.location, 0) if s != f.location else 0)
                for s in src_locs
            )
            weights.append(float(f.duration + t_in))

        # 3. Solve Multi-Deadline Time-Budget Knapsack LP in HiGHS (minimize -sum x_f)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)

        h.addVars(k, [0.0] * k, [1.0] * k)
        h.changeColsCost(k, list(range(k)), [-1.0] * k)

        deadlines = sorted({f.window_end for f in reachable})
        for D in deadlines:
            idxs = [i for i, f in enumerate(reachable) if f.window_end <= D]
            vals = [weights[i] for i in idxs]
            rhs = float(max(0, D - cur_t))
            h.addRow(0.0, rhs, len(idxs), idxs, vals)

        h.run()
        status = h.getModelStatus()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if status != highspy.HighsModelStatus.kOptimal:
            max_add = len(reachable)
        else:
            lp_max_add = -float(h.getObjectiveValue())
            max_add = min(len(reachable), math.floor(lp_max_add + 1e-6))

        min_missed = float(len(unvisited) - max_add)
        return BoundResult(
            feasible=True,
            lower_bound=min_missed,
            solve_time_ms=elapsed_ms,
        )

    def extract_feasibility_core(
        self, state: PartialState, bound_result: BoundResult
    ) -> frozenset[str] | None:
        return state.decision_ids if state.decisions else None

    def extract_optimality_core(
        self,
        state: PartialState,
        z_inc: float,
        bound_result: BoundResult,
        eps: float = 1e-6,
    ) -> tuple[frozenset[str], float] | None:
        if not state.decisions or bound_result.lower_bound < z_inc - eps:
            return None
        return state.decision_ids, bound_result.lower_bound
