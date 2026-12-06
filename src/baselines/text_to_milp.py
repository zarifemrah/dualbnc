"""One-Shot Text-to-MILP baseline: LLM writes a Python solver script executed in a subprocess."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from src.core.engine import SearchResult, SearchStats
from src.core.problem import PartialState, SemanticCombinatorialProblem


@dataclass
class TextToMILPTelemetry:
    """Diagnostic failure breakdown for One-Shot or Iterative Text-to-MILP."""

    code_extracted: bool = False
    exec_succeeded: bool = False
    valid_json_output: bool = False
    feasible_solution: bool = False
    rounds_used: int = 1
    error_summary: str = ""
    round_errors: list[str] | None = None


def _extract_python_code(text: str) -> str | None:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return None


def run_text_to_milp(
    problem: SemanticCombinatorialProblem,
    mlx_runner,
    max_tokens: int = 1200,
    timeout_s: float = 10.0,
) -> tuple[SearchResult, TextToMILPTelemetry]:
    """Ask the local LLM to formulate and solve `problem` in one shot via Python/OR-Tools/HiGHS."""
    t0 = time.perf_counter()
    stats = SearchStats()
    diag = TextToMILPTelemetry()

    prompt = (
        "You are an operations research engineer.\n"
        "Write a complete, self-contained Python 3 script using `ortools.sat.python.cp_model` "
        "or `highspy` (both are installed) to solve the optimization problem below.\n"
        "At the end, print ONLY a single JSON array of the exact chosen decision_id strings "
        "in stage order (for example, `[\"t0=m1\", \"t1=m0\", ...]` for task assignment or "
        "`[\"s0=Rome\", \"s1=Lyon\", ...]` for trip planning).\n"
        "Output the script inside a ```python ... ``` code block.\n\n"
        f"PROBLEM:\n{problem.describe_problem()}\n\n"
        "```python\n"
    )

    gen = mlx_runner.generate_from_prefix(
        prefix_key=None,
        suffix_text=prompt,
        max_tokens=max_tokens,
        temp=0.0,
        stop_strings=("```\n",),
    )
    stats.tokens_generated = gen.generation_tokens
    stats.prompt_tokens = gen.prompt_tokens
    stats.llm_calls = 1
    stats.llm_time_ms = gen.prefill_ms + gen.decode_ms

    full_text = "```python\n" + gen.text
    code = _extract_python_code(full_text)
    if not code:
        # Fallback: take everything up to ``` if closing fence was truncated
        code = gen.text.split("```")[0].strip()

    best_state: PartialState | None = None
    best_cost = float("inf")

    if code:
        diag.code_extracted = True
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "solve.py"
            script_path.write_text(code)
            try:
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if proc.returncode == 0:
                    diag.exec_succeeded = True
                    # Parse last JSON array from stdout
                    matches = re.findall(r"\[[^\]]*\]", proc.stdout, flags=re.DOTALL)
                    if matches:
                        arr = json.loads(matches[-1])
                        if isinstance(arr, list) and len(arr) == problem.num_stages:
                            diag.valid_json_output = True
                            state = PartialState()
                            valid_chain = True
                            for cid in arr:
                                cands = {c.decision_id: c for c in problem.candidate_decisions(state)}
                                if str(cid) not in cands:
                                    valid_chain = False
                                    diag.error_summary = f"invalid_decision_id:{cid}"
                                    break
                                state = state.extend(cands[str(cid)])
                            if valid_chain and problem.is_complete(state):
                                feas, cost, _, reason = problem.evaluate_complete(state)
                                if feas:
                                    diag.feasible_solution = True
                                    best_state = state
                                    best_cost = cost
                                else:
                                    diag.error_summary = f"infeasible:{reason}"
                        else:
                            diag.error_summary = "wrong_length_json"
                    else:
                        diag.error_summary = "no_json_in_stdout"
                else:
                    diag.error_summary = f"runtime_error:{proc.stderr.strip()[-120:]}"
            except subprocess.TimeoutExpired:
                diag.error_summary = "timeout"
            except Exception as e:
                diag.error_summary = f"parse_error:{e}"
    else:
        diag.error_summary = "no_code_extracted"

    stats.total_time_ms = (time.perf_counter() - t0) * 1000.0
    return (
        SearchResult(
            instance_id=problem.instance_id,
            feasible=(best_state is not None),
            best_cost=best_cost,
            best_state=best_state,
            global_lower_bound=-float("inf"),
            optimality_gap=float("inf"),
            certified_optimal=False,
            stopped_by_budget=False,
            stats=stats,
        ),
        diag,
    )


def _execute_and_validate_script(
    code: str,
    problem: SemanticCombinatorialProblem,
    timeout_s: float,
) -> tuple[bool, PartialState | None, float, str, bool, bool]:
    """Execute a generated Python solver script and validate its JSON decision sequence.

    Returns:
        (feasible, best_state, best_cost, error_msg, exec_ok, valid_json)
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "solve.py"
        script_path.write_text(code)
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                err = proc.stderr.strip()[-400:]
                return False, None, float("inf"), f"RuntimeError/SyntaxError:\n{err}", False, False

            matches = re.findall(r"\[[^\]]*\]", proc.stdout, flags=re.DOTALL)
            if not matches:
                return (
                    False,
                    None,
                    float("inf"),
                    f"No JSON array found in stdout. Output was: {proc.stdout.strip()[-200:]}",
                    True,
                    False,
                )
            arr = json.loads(matches[-1])
            if not isinstance(arr, list) or len(arr) == 0:
                return False, None, float("inf"), "Empty or non-list JSON output.", True, False

            state = PartialState()
            for cid in arr:
                cands = {c.decision_id: c for c in problem.candidate_decisions(state)}
                if str(cid) not in cands:
                    sample_ids = list(cands.keys())[:5]
                    return (
                        False,
                        None,
                        float("inf"),
                        f"Invalid decision_id '{cid}' at stage {state.depth}. Valid examples: {sample_ids}",
                        True,
                        False,
                    )
                state = state.extend(cands[str(cid)])
                sem_ok, _, sem_reason = problem.check_semantic(state)
                if not sem_ok:
                    return (
                        False,
                        None,
                        float("inf"),
                        f"Semantic policy violation at stage {state.depth - 1} ({cid}): {sem_reason}",
                        True,
                        True,
                    )

            if not problem.is_complete(state):
                return (
                    False,
                    None,
                    float("inf"),
                    f"Incomplete plan of length {len(arr)} (expected complete solution).",
                    True,
                    True,
                )

            feas, cost, _, reason = problem.evaluate_complete(state)
            if feas:
                return True, state, cost, "", True, True
            return False, None, float("inf"), f"Infeasible solution: {reason}", True, True

        except subprocess.TimeoutExpired:
            return False, None, float("inf"), f"Script timed out after {timeout_s}s.", False, False
        except Exception as exc:
            return False, None, float("inf"), f"JSON/Validation error: {exc}", False, False


def run_iterative_text_to_milp(
    problem: SemanticCombinatorialProblem,
    mlx_runner,
    max_rounds: int = 4,
    max_tokens_per_round: int = 1800,
    total_token_budget: int = 6000,
    timeout_s: float = 10.0,
) -> tuple[SearchResult, TextToMILPTelemetry]:
    """OptiMUS-style Iterative Self-Debugging Text-to-MILP baseline.

    Generates a Python CP-SAT/HiGHS solver script, executes it, validates feasibility,
    and feeds exact tracebacks or constraint-violation diagnostics back to the LLM for up
    to `max_rounds` repair iterations within `total_token_budget`.
    """
    t0 = time.perf_counter()
    stats = SearchStats()
    diag = TextToMILPTelemetry(rounds_used=0, round_errors=[])

    # Build a concrete stage-0 example ID so formatting errors are minimized
    init_cands = problem.candidate_decisions(PartialState())
    example_id = init_cands[0].decision_id if init_cands else "t0=m0"

    base_prompt = (
        "You are an expert operations research engineer.\n"
        "Write a complete, self-contained Python 3 script using `ortools.sat.python.cp_model` "
        "or `highspy` (both are installed) to solve the optimization problem below to exact optimality.\n"
        f"Print ONLY a single JSON array of the chosen decision_id strings in stage order "
        f"(stage-0 decision_id format example: `{example_id}`).\n"
        "Output the script inside a ```python ... ``` code block.\n\n"
        f"PROBLEM:\n{problem.describe_problem()}\n\n"
    )

    best_state: PartialState | None = None
    best_cost = float("inf")
    last_code = ""
    last_error = ""

    for rnd in range(1, max_rounds + 1):
        rem_budget = total_token_budget - stats.tokens_generated
        if rem_budget <= 100:
            break
        diag.rounds_used = rnd

        if rnd == 1:
            prompt = base_prompt + "```python\n"
        else:
            prompt = (
                base_prompt
                + f"YOUR PREVIOUS SCRIPT (Round {rnd - 1}) FAILED:\n"
                + f"```python\n{last_code[:2000]}\n```\n"
                + f"ERROR / VERIFIER FEEDBACK:\n{last_error}\n\n"
                + "Fix the bug or missing constraint and output ONLY the corrected complete Python script:\n"
                + "```python\n"
            )

        gen = mlx_runner.generate_from_prefix(
            prefix_key=None,
            suffix_text=prompt,
            max_tokens=min(max_tokens_per_round, rem_budget),
            temp=0.0,
            stop_strings=("```\n",),
        )
        stats.tokens_generated += gen.generation_tokens
        stats.prompt_tokens += gen.prompt_tokens
        stats.llm_calls += 1
        stats.llm_time_ms += gen.prefill_ms + gen.decode_ms

        full_text = "```python\n" + gen.text
        code = _extract_python_code(full_text) or gen.text.split("```")[0].strip()
        if not code:
            last_error = "No Python code block was extracted."
            assert diag.round_errors is not None
            diag.round_errors.append(last_error)
            diag.error_summary = last_error
            continue

        diag.code_extracted = True
        last_code = code
        feas, st, cost, err, exec_ok, valid_json = _execute_and_validate_script(
            code, problem, timeout_s
        )
        diag.exec_succeeded = diag.exec_succeeded or exec_ok
        diag.valid_json_output = diag.valid_json_output or valid_json

        if feas and st is not None:
            diag.feasible_solution = True
            diag.error_summary = ""
            best_state = st
            best_cost = cost
            break

        last_error = err
        assert diag.round_errors is not None
        diag.round_errors.append(err)
        diag.error_summary = err

    stats.total_time_ms = (time.perf_counter() - t0) * 1000.0
    return (
        SearchResult(
            instance_id=problem.instance_id,
            feasible=(best_state is not None),
            best_cost=best_cost,
            best_state=best_state,
            global_lower_bound=-float("inf"),
            optimality_gap=float("inf"),
            certified_optimal=False,
            stopped_by_budget=(stats.tokens_generated >= total_token_budget),
            stats=stats,
        ),
        diag,
    )
