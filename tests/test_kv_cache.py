"""Tests for local MLX runner: throughput, determinism, and prefix KV-cache branching."""

from __future__ import annotations

import pytest

try:
    import mlx.core as mx

    _HAS_METAL = mx.metal.is_available()
except Exception:
    _HAS_METAL = False


@pytest.mark.skipif(not _HAS_METAL, reason="Requires Apple Silicon Metal GPU (run outside sandbox)")
def test_prefix_kv_cache_branching_and_determinism() -> None:
    from src.llm.mlx_runner import MLXRunner

    runner = MLXRunner(model_id="mlx-community/Qwen3.5-9B-4bit", seed=123)

    shared_prefix = (
        "You are an operations research optimization assistant.\n"
        "Problem: Assign 4 tasks to 3 machines to minimize total cost.\n"
        "Machine A has capacity 5. Machine B has capacity 4. Machine C has capacity 6.\n"
        "Task 1 requires 2 units. Task 2 requires 3 units. Task 3 requires 2 units.\n"
    )
    branch_1_suffix = "Branch 1: Task 1 is assigned to Machine A. Reply with ONLY one word: OK."
    branch_2_suffix = "Branch 2: Task 1 is assigned to Machine B. Reply with ONLY one word: YES."

    n_prefilled = runner.prefill_prefix("root", shared_prefix, lower_bound=10.0)
    assert n_prefilled > 20

    # Branch 1 using cached prefix
    res_b1_cached = runner.generate_from_prefix(
        prefix_key="root",
        suffix_text=branch_1_suffix,
        max_tokens=16,
        temp=0.0,
    )
    assert res_b1_cached.cache_hit_tokens == n_prefilled
    assert res_b1_cached.prompt_tokens < n_prefilled

    # Branch 2 using the SAME cached prefix (must not be corrupted by Branch 1!)
    res_b2_cached = runner.generate_from_prefix(
        prefix_key="root",
        suffix_text=branch_2_suffix,
        max_tokens=16,
        temp=0.0,
    )
    assert res_b2_cached.cache_hit_tokens == n_prefilled

    # Re-run Branch 1 to verify cloning did not mutate root cache
    res_b1_repeat = runner.generate_from_prefix(
        prefix_key="root",
        suffix_text=branch_1_suffix,
        max_tokens=16,
        temp=0.0,
    )
    assert res_b1_repeat.text == res_b1_cached.text

    # Compare against uncached full prompt (greedy temp=0.0)
    res_b2_uncached = runner.generate_from_prefix(
        prefix_key=None,
        suffix_text=shared_prefix + branch_2_suffix,
        max_tokens=16,
        temp=0.0,
    )
    assert res_b2_cached.text == res_b2_uncached.text
    print(
        f"\n[MLX Benchmark] model={runner.model_id} | load={runner.load_time_s:.2f}s | "
        f"prefill_tps={res_b2_uncached.prompt_tps:.1f} | decode_tps={res_b2_cached.generation_tps:.1f} | "
        f"cached_prompt_toks={res_b2_cached.prompt_tokens} vs uncached={res_b2_uncached.prompt_tokens}"
    )
