"""Local Apple Silicon MLX runner with prefix-shared KV-cache branching and token accounting."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler


@dataclass
class GenerationStats:
    """Exact token and latency telemetry for a single LLM call."""

    text: str
    prompt_tokens: int
    generation_tokens: int
    cache_hit_tokens: int
    prefill_ms: float
    decode_ms: float
    prompt_tps: float
    generation_tps: float


@dataclass
class PrefixCacheEntry:
    """Cached KV state for a tokenized prefix, tagged with MIP bound for eviction."""

    prefix_key: str
    token_ids: tuple[int, ...]
    cache: list[Any]
    lower_bound: float = 0.0
    last_used: float = field(default_factory=time.monotonic)


def clone_prompt_cache(cache: list[Any]) -> list[Any]:
    """Deep-clone an MLX prompt cache so sibling branches do not mutate shared state.

    Works for both standard KVCache (pure attention) and hybrid ArraysCache/KVCache
    models (e.g., Qwen3.5 Gated DeltaNet + Attention).
    """
    return copy.deepcopy(cache)


class MLXRunner:
    """Deterministic local MLX runner with prefix-shared KV-cache snapshots.

    Features:
    - Prefills shared system+instance prompt once and clones cache per branch.
    - Supports MIP-bound-guided cache eviction (evicts highest lower_bound entries first)
      to stay comfortably within 32 GB Unified Memory on Apple Silicon.
    - Tracks exact generated tokens, prompt tokens, cache-hit tokens, and wall-clock splits.
    """

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3.5-9B-4bit",
        max_cached_prefixes: int = 32,
        seed: int = 42,
    ) -> None:
        self.model_id = model_id
        self.max_cached_prefixes = max_cached_prefixes
        self.seed = seed

        t0 = time.perf_counter()
        self.model, self.tokenizer = load(model_id)
        self.load_time_s = time.perf_counter() - t0

        self._prefix_store: dict[str, PrefixCacheEntry] = {}
        self.total_prompt_tokens: int = 0
        self.total_generation_tokens: int = 0
        self.total_cache_hit_tokens: int = 0
        self.total_llm_ms: float = 0.0
        self.total_calls: int = 0

    def reset_stats(self) -> None:
        self.total_prompt_tokens = 0
        self.total_generation_tokens = 0
        self.total_cache_hit_tokens = 0
        self.total_llm_ms = 0.0
        self.total_calls = 0

    def clear_prefix_cache(self) -> None:
        self._prefix_store.clear()

    def encode_text(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=add_special_tokens))

    def _evict_if_needed(self) -> None:
        """Evict worst-lower-bound (highest z_lb) cached prefixes when over capacity."""
        while len(self._prefix_store) >= self.max_cached_prefixes:
            # Never evict "root" if other entries exist
            evictable = [k for k in self._prefix_store if k != "root"]
            if not evictable:
                break
            worst_key = max(
                evictable,
                key=lambda k: (self._prefix_store[k].lower_bound, -self._prefix_store[k].last_used),
            )
            del self._prefix_store[worst_key]

    def prefill_prefix(
        self,
        prefix_key: str,
        prefix_text: str,
        lower_bound: float = 0.0,
    ) -> int:
        """Prefill and store a reusable KV-cache snapshot for a shared prompt prefix.

        Returns the number of tokens prefilled.
        """
        token_ids = self.encode_text(prefix_text, add_special_tokens=True)
        cache = make_prompt_cache(self.model)

        t0 = time.perf_counter()
        # Run model forward pass on prefix tokens to populate KV cache
        tokens_arr = mx.array([token_ids])
        _ = self.model(tokens_arr, cache=cache)
        mx.eval([c.state for c in cache])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self._evict_if_needed()
        self._prefix_store[prefix_key] = PrefixCacheEntry(
            prefix_key=prefix_key,
            token_ids=tuple(token_ids),
            cache=cache,
            lower_bound=lower_bound,
        )
        self.total_prompt_tokens += len(token_ids)
        self.total_llm_ms += elapsed_ms
        return len(token_ids)

    def generate_from_prefix(
        self,
        prefix_key: str | None,
        suffix_text: str,
        max_tokens: int = 128,
        temp: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        stop_strings: tuple[str, ...] = (),
    ) -> GenerationStats:
        """Generate completion conditioned on an optional prefilled prefix KV-cache."""
        mx.random.seed(self.seed if seed is None else seed)
        sampler = make_sampler(temp=temp, top_p=top_p)

        cache_hit_tokens = 0
        if prefix_key is not None and prefix_key in self._prefix_store:
            entry = self._prefix_store[prefix_key]
            entry.last_used = time.monotonic()
            prompt_cache = clone_prompt_cache(entry.cache)
            cache_hit_tokens = len(entry.token_ids)
            # Encode suffix without duplicate BOS token
            prompt_tokens_list = self.encode_text(suffix_text, add_special_tokens=False)
            if not prompt_tokens_list:
                # mlx_lm requires non-empty prompt; feed last prefix token if suffix empty
                prompt_tokens_list = [entry.token_ids[-1]]
                if can_trim_prompt_cache(prompt_cache):
                    trim_prompt_cache(prompt_cache, 1)
                    cache_hit_tokens -= 1
            prompt_input: str | list[int] = prompt_tokens_list
        else:
            prompt_cache = make_prompt_cache(self.model)
            prompt_input = suffix_text

        t_start = time.perf_counter()
        chunks: list[str] = []
        accumulated = ""
        last_resp = None
        for resp in stream_generate(
            self.model,
            self.tokenizer,
            prompt=prompt_input,
            max_tokens=max_tokens,
            sampler=sampler,
            prompt_cache=prompt_cache,
        ):
            chunks.append(resp.text)
            accumulated += resp.text
            last_resp = resp
            if stop_strings and any(s in accumulated for s in stop_strings):
                break
        total_ms = (time.perf_counter() - t_start) * 1000.0

        text = "".join(chunks)
        prompt_tokens = last_resp.prompt_tokens if last_resp else 0
        gen_tokens = last_resp.generation_tokens if last_resp else 0
        prompt_tps = last_resp.prompt_tps if last_resp else 0.0
        gen_tps = last_resp.generation_tps if last_resp else 0.0

        prefill_ms = (prompt_tokens / prompt_tps * 1000.0) if prompt_tps > 0 else 0.0
        decode_ms = max(0.0, total_ms - prefill_ms)

        self.total_prompt_tokens += prompt_tokens
        self.total_generation_tokens += gen_tokens
        self.total_cache_hit_tokens += cache_hit_tokens
        self.total_llm_ms += total_ms
        self.total_calls += 1

        return GenerationStats(
            text=text,
            prompt_tokens=prompt_tokens,
            generation_tokens=gen_tokens,
            cache_hit_tokens=cache_hit_tokens,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            prompt_tps=prompt_tps,
            generation_tps=gen_tps,
        )
