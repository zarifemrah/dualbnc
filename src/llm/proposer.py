"""Decision proposers: abstract interface, deterministic MockProposer, and local MLX proposer."""

from __future__ import annotations

import json
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.core.problem import Decision, PartialState, SemanticCombinatorialProblem


@dataclass
class ProposalResult:
    """Output of a proposer call at a search node."""

    proposals: list[tuple[Decision, float]]  # (decision, log_prob) ordered best-first
    tokens_generated: int
    prompt_tokens: int
    latency_ms: float
    raw_text: str = ""


class DecisionProposer(ABC):
    """Proposes ranked candidate next decisions at a partial state."""

    def prepare_instance(self, problem: SemanticCombinatorialProblem) -> None:
        """Optional hook to prefill shared system+problem KV-cache once per instance."""

    @abstractmethod
    def propose(
        self,
        problem: SemanticCombinatorialProblem,
        state: PartialState,
        candidates: list[Decision],
        active_cuts: list[str],
        z_inc: float,
        k: int = 3,
    ) -> ProposalResult:
        """Rank up to `k` candidate decisions from `candidates`."""


class MockProposer(DecisionProposer):
    """Deterministic noisy-cost proposer for rapid soundness testing & algorithmic ablations.

    Simulates realistic LLM proposal behavior: favors lower step-cost candidates with
    tunable Gaussian noise `noise_std`, while charging a realistic fixed token count
    `tokens_per_call` so compute-matched ablations work identically to live LLM runs.
    """

    def __init__(
        self,
        noise_std: float = 5.0,
        tokens_per_call: int = 120,
        seed: int = 42,
    ) -> None:
        self.noise_std = noise_std
        self.tokens_per_call = tokens_per_call
        self.rng = random.Random(seed)

    def propose(
        self,
        problem: SemanticCombinatorialProblem,
        state: PartialState,
        candidates: list[Decision],
        active_cuts: list[str],
        z_inc: float,
        k: int = 3,
    ) -> ProposalResult:
        scored: list[tuple[float, Decision]] = []
        for c in candidates:
            noisy_score = c.cost + self.rng.gauss(0.0, self.noise_std)
            scored.append((noisy_score, c))
        scored.sort(key=lambda x: x[0])

        chosen = scored[:k]
        # Convert negative scores to pseudo log-probs
        proposals = [(c, -0.1 * (i + 1)) for i, (_, c) in enumerate(chosen)]
        return ProposalResult(
            proposals=proposals,
            tokens_generated=self.tokens_per_call,
            prompt_tokens=200,
            latency_ms=0.1,
            raw_text=json.dumps([c.decision_id for c, _ in proposals]),
        )


class ClassicalGreedyProposer(DecisionProposer):
    """Zero-token classical Branch-and-Bound branching baseline (ascending step cost)."""

    def propose(
        self,
        problem: SemanticCombinatorialProblem,
        state: PartialState,
        candidates: list[Decision],
        active_cuts: list[str],
        z_inc: float,
        k: int = 3,
    ) -> ProposalResult:
        ordered = sorted(candidates, key=lambda c: (c.cost, c.decision_id))[:k]
        proposals = [(c, -0.1 * (i + 1)) for i, c in enumerate(ordered)]
        return ProposalResult(
            proposals=proposals,
            tokens_generated=0,
            prompt_tokens=0,
            latency_ms=0.0,
            raw_text="[classical_greedy]",
        )


class ClassicalRandomProposer(DecisionProposer):
    """Zero-token classical random branching baseline (policy-blind)."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def propose(
        self,
        problem: SemanticCombinatorialProblem,
        state: PartialState,
        candidates: list[Decision],
        active_cuts: list[str],
        z_inc: float,
        k: int = 3,
    ) -> ProposalResult:
        ordered = list(candidates)
        self.rng.shuffle(ordered)
        ordered = ordered[:k]
        proposals = [(c, -0.1 * (i + 1)) for i, c in enumerate(ordered)]
        return ProposalResult(
            proposals=proposals,
            tokens_generated=0,
            prompt_tokens=0,
            latency_ms=0.0,
            raw_text="[classical_random]",
        )


class MLXDecisionProposer(DecisionProposer):
    """Local Apple Silicon MLX LLM proposer with prefix-shared KV-cache reuse."""

    def __init__(
        self,
        runner,  # MLXRunner (avoid top-level mlx import so CPU tests stay sandboxed)
        max_tokens: int = 96,
        temp: float = 0.0,
        top_p: float = 0.95,
    ) -> None:
        self.runner = runner
        self.max_tokens = max_tokens
        self.temp = temp
        self.top_p = top_p
        self._prefix_key: str | None = None

    def prepare_instance(self, problem: SemanticCombinatorialProblem) -> None:
        self.runner.clear_prefix_cache()
        system_prefix = (
            "You are an expert combinatorial optimization reasoning agent.\n"
            "Your goal is to select the best next decisions that satisfy ALL semantic "
            "and resource constraints while MINIMIZING total cost.\n"
            "Always respond ONLY with a JSON array of up to k decision_id strings "
            'ranked from best to worst, e.g. ["id1", "id2", "id3"]. No extra text.\n\n'
            f"PROBLEM:\n{problem.describe_problem()}\n\n"
        )
        self._prefix_key = f"inst_{problem.instance_id}"
        self.runner.prefill_prefix(self._prefix_key, system_prefix, lower_bound=0.0)

    def propose(
        self,
        problem: SemanticCombinatorialProblem,
        state: PartialState,
        candidates: list[Decision],
        active_cuts: list[str],
        z_inc: float,
        k: int = 3,
    ) -> ProposalResult:
        if len(candidates) <= 1:
            # No LLM call needed if only 1 candidate survived cut filtering!
            return ProposalResult(
                proposals=[(candidates[0], 0.0)] if candidates else [],
                tokens_generated=0,
                prompt_tokens=0,
                latency_ms=0.0,
                raw_text="[forced_single_candidate]",
            )

        state_prompt = problem.format_state_prompt(state, candidates, active_cuts, z_inc)
        suffix = (
            f"CURRENT SEARCH NODE:\n{state_prompt}\n"
            f"Return ONLY a JSON array of up to {min(k, len(candidates))} valid decision_id "
            f"strings from the available choices above, ranked best to worst:\n["
        )

        stats = self.runner.generate_from_prefix(
            prefix_key=self._prefix_key,
            suffix_text=suffix,
            max_tokens=self.max_tokens,
            temp=self.temp,
            top_p=self.top_p,
            stop_strings=("]", "\n\n"),
        )

        raw = "[" + stats.text
        cand_map = {c.decision_id: c for c in candidates}
        parsed_ids = self._parse_decision_ids(raw, cand_map)

        # Fill up to k with any unmentioned candidates (preserving fallback completeness)
        seen = set(parsed_ids)
        for c in candidates:
            if len(parsed_ids) >= min(k, len(candidates)):
                break
            if c.decision_id not in seen:
                parsed_ids.append(c.decision_id)
                seen.add(c.decision_id)

        proposals = [
            (cand_map[cid], -0.1 * (i + 1)) for i, cid in enumerate(parsed_ids[:k])
        ]
        return ProposalResult(
            proposals=proposals,
            tokens_generated=stats.generation_tokens,
            prompt_tokens=stats.prompt_tokens,
            latency_ms=stats.prefill_ms + stats.decode_ms,
            raw_text=raw,
        )

    @staticmethod
    def _parse_decision_ids(raw: str, cand_map: dict[str, Decision]) -> list[str]:
        # Try JSON array extraction first
        match = re.search(r"\[[^\]]*\]", raw, flags=re.DOTALL)
        if match:
            try:
                arr = json.loads(match.group(0))
                if isinstance(arr, list):
                    valid = []
                    for item in arr:
                        s = str(item).strip()
                        if s in cand_map and s not in valid:
                            valid.append(s)
                    if valid:
                        return valid
            except json.JSONDecodeError:
                pass

        # Fallback: scan for known candidate IDs in order of appearance
        found: list[tuple[int, str]] = []
        for cid in cand_map:
            pos = raw.find(cid)
            if pos != -1:
                found.append((pos, cid))
        found.sort(key=lambda x: x[0])
        return [cid for _, cid in found]
