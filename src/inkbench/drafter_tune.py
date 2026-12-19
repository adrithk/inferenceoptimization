"""Lightweight MLX multi-step distillation trainer for `DSparkDrafterMLX`.

Improves DSpark's multi-step acceptance rate (especially on code, math, and
prose) while adding ZERO inference latency by adapting the 4.53M-parameter
Markov RNN head + tap-fusion + mask/norm parameters (plus optional rank-16
LoRA on the 3 transformer layers' `o_proj` and `down_proj`).

Pipeline:
  1. `collect_traces(...)`:
     Runs the target model (exact speculative or serial greedy) on the 30-prompt
     `TRAIN_PROMPTS` corpus (100% disjoint from `inkbench.prompts`) for
     `tokens_per_prompt=256`, recording full tokens, 4-layer target taps
     `float16 [N, 4, 2304]`, unique token embeddings, and 7-step training
     targets to `.local/drafter/train_traces.npz`.
  2. `train_adapter(...)`:
     - Default (`head_only=True`): precomputes pre-`final_norm` 3-layer hidden
       states `h_raw` ONCE per trace, then trains `rnn_proj_w/b`,
       `hidden_out_w/b`, `fuse_weight`, `final_norm`, and `head_dflare_norm`
       with multi-step teacher-forced + scheduled-sampling weighted CE over the
       frozen 16K shortlist LM head + softcap(30.0) and L2 anchor regularization
       toward the original weights (~20-30s on M5 Metal).
     - Optional (`head_only=False` / `--train-3layers`): additionally backprops
       through the 3 DSpark layers to train `fuse_weight[0:3]`, `mask_embed`,
       and optional rank-16 LoRA on `o_proj` and `down_proj`.
     Saves a standalone `<15 MB` adapter to `.local/drafter/m5_adapter.safetensors`.
  3. `apply_adapter(drafter, adapter_path)`:
     Replaces `drafter.rnn_proj_w/b`, `hidden_out_w/b`, `fuse_alpha` (and
     `fuse_weight`), `mask_embed`, `final_norm`, `head_dflare_norm` (plus any
     saved LoRA adapters) in-place, preserving exact callable compatibility with
     `m5_decode.compiled_linear_rollout` with zero code changes.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import struct
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import LOCAL

DEFAULT_TRACES_PATH = LOCAL / "drafter" / "train_traces.npz"
DEFAULT_HIDDEN_CACHE_PATH = LOCAL / "drafter" / "train_hidden_cache.npz"
DEFAULT_ADAPTER_PATH = LOCAL / "drafter" / "m5_adapter.safetensors"
DEFAULT_TAP_VISITS: tuple[int, ...] = (5, 23, 41, 48)
DEFAULT_STEP_WEIGHTS: tuple[float, ...] = (1.0, 0.85, 0.70, 0.55, 0.45, 0.35, 0.25)
DEFAULT_SHORTLIST_LIMIT = 16384
ADAPTER_FORMAT = "inkbench-dspark-adapter-v1"

DRAFTER_FILES: dict[str, str] = {
    "default": "mtp_4bit.safetensors",
    "specialist": "mtp_4bit_8p9gb_v2.safetensors",
}

# 30 diverse, rich training prompts (10 coding across Python/C++/Rust/SQL/JS-TS,
# 10 math/logic/reasoning, 10 technical/creative prose). Strictly standalone and
# 100% disjoint from any held-out evaluation prompts.
TRAIN_PROMPT_SPECS: tuple[dict[str, str], ...] = (
    # --- Coding (10 prompts: Python, C++, Rust, SQL, JS/TS) ---
    {
        "id": "code_py_1",
        "category": "code",
        "prompt": (
            "Implement a thread-safe LRU cache with per-entry TTL expiration in Python "
            "using `collections.OrderedDict`, `threading.RLock`, and `time.monotonic`. "
            "Support `get(key)`, `put(key, value, ttl=None)`, `invalidate(key)`, "
            "`prune_expired()`, and a `stats()` method returning hits, misses, and evictions. "
            "Include type annotations and briefly analyze time complexity."
        ),
    },
    {
        "id": "code_py_2",
        "category": "code",
        "prompt": (
            "Write a complete recursive-descent arithmetic expression lexer, parser, and "
            "evaluator in Python with no third-party dependencies. Support `+`, `-`, `*`, "
            "`/`, right-associative `**`, unary `+`/`-`, parentheses, floating-point "
            "literals, and variable bindings from a dict, raising structured syntax errors "
            "with exact character offsets."
        ),
    },
    {
        "id": "code_cpp_1",
        "category": "code",
        "prompt": (
            "Implement a header-only lock-free single-producer single-consumer (SPSC) "
            "bounded ring buffer `SpscQueue<T, Capacity>` in modern C++20. Use `std::atomic` "
            "with explicit `memory_order_acquire`/`memory_order_release` semantics, align "
            "head and tail indices to separate cache lines (`alignas(64)`) to avoid false "
            "sharing, and implement `try_push`, `try_pop`, `size_approx`, and `empty`."
        ),
    },
    {
        "id": "code_cpp_2",
        "category": "code",
        "prompt": (
            "Write a C++20 fixed-size intrusive slab allocator template "
            "`SlabAllocator<T, SlotsPerChunk>` that manages aligned raw byte chunks with an "
            "embedded intrusive free list, placement-new `create(args...)`, explicit "
            "`destroy(T*)`, and non-copyable RAII cleanup in the destructor. Briefly explain "
            "how alignment and strict-aliasing constraints are satisfied."
        ),
    },
    {
        "id": "code_rust_1",
        "category": "code",
        "prompt": (
            "Implement a compact radix trie (compressed prefix tree) over UTF-8 strings in "
            "safe Rust (`#![forbid(unsafe_code)]`) supporting `insert(&mut self, key: &str, "
            "val: V)`, `get(&self, key: &str) -> Option<&V>`, and `keys_with_prefix(&self, "
            "prefix: &str) -> Vec<String>`. Include a concise unit test module covering "
            "edge splits, exact matches, and shared prefixes."
        ),
    },
    {
        "id": "code_rust_2",
        "category": "code",
        "prompt": (
            "Write a bounded multi-worker thread pool with graceful shutdown in Rust using "
            "only the standard library (`std::sync::{Arc, Mutex, Condvar}`, `VecDeque`, "
            "`std::thread`). Support submitting `FnOnce() + Send + 'static` tasks, blocking "
            "backpressure when the queue is full, panic containment via `catch_unwind`, and "
            "a `Drop` implementation that drains pending work cleanly."
        ),
    },
    {
        "id": "code_sql_1",
        "category": "code",
        "prompt": (
            "Given PostgreSQL tables `accounts(account_id, signup_date, plan_tier)`, "
            "`usage_daily(account_id, event_date, api_calls)`, and "
            "`invoices(invoice_id, account_id, billed_at, amount_cents, status)`, write a "
            "single SQL query using CTEs and window functions to build a weekly signup cohort "
            "retention table with 4-week rolling active rate and net dollar retention per "
            "plan tier. Explain each CTE clearly."
        ),
    },
    {
        "id": "code_sql_2",
        "category": "code",
        "prompt": (
            "Design a normalized PostgreSQL schema for a multi-warehouse double-entry "
            "inventory ledger (`warehouses`, `skus`, `stock_balances`, `ledger_entries`). "
            "Write a PL/pgSQL procedure `transfer_stock(...)` that enforces idempotency keys, "
            "acquires row locks via `SELECT ... FOR UPDATE` in deterministic primary-key "
            "order to prevent deadlocks, and rejects negative inventory."
        ),
    },
    {
        "id": "code_js_1",
        "category": "code",
        "prompt": (
            "Implement a fine-grained reactive signal library in TypeScript with "
            "`createSignal<T>`, `createComputed<T>`, `createEffect`, and `batch(fn)`. "
            "Use dynamic dependency tracking, dispose stale subscriptions on re-run, and "
            "guarantee glitch-free topological updates on diamond dependency graphs. "
            "Include a short runnable usage example."
        ),
    },
    {
        "id": "code_js_2",
        "category": "code",
        "prompt": (
            "Write an ESM JavaScript token-bucket rate limiter class `RateLimiter` for "
            "Node.js HTTP servers with zero external packages. Support configurable refill "
            "rate, burst capacity, per-route overrides, fractional token accounting using "
            "`performance.now()`, `Retry-After` computation, and lazy periodic eviction of "
            "idle keys to bound memory."
        ),
    },
    # --- Math / Logic / Reasoning (10 prompts) ---
    {
        "id": "math_num_1",
        "category": "math",
        "prompt": (
            "Prove rigorously that there are infinitely many prime numbers congruent to "
            "3 modulo 4 using a Euclid-style construction. Then explain precisely why the "
            "naive product-plus-one construction fails for primes congruent to 1 modulo 4, "
            "and sketch the corrected proof using `N = (2 * p1 * ... * pk)^2 + 1` and "
            "Euler's criterion."
        ),
    },
    {
        "id": "math_comb_1",
        "category": "math",
        "prompt": (
            "Derive the closed-form formula for the number of derangements D_n of n items "
            "via inclusion-exclusion, prove the combinatorial recurrence "
            "D_n = (n - 1)(D_{n-1} + D_{n-2}) directly by classifying where element 1 maps, "
            "and compute the exact reduced fraction for the probability that a uniform random "
            "permutation of 7 elements has exactly 2 fixed points."
        ),
    },
    {
        "id": "math_prob_1",
        "category": "math",
        "prompt": (
            "Analyze the coupon collector problem with n equally likely distinct coupons. "
            "Express the waiting time T as a sum of independent geometric random variables, "
            "derive exact formulas for E[T] and Var(T), evaluate both numerically for n = 12 "
            "to three decimal places, and apply Chebyshev's inequality to bound "
            "P(|T - E[T]| >= 25)."
        ),
    },
    {
        "id": "math_linalg_1",
        "category": "math",
        "prompt": (
            "Prove that every real symmetric n x n matrix has exclusively real eigenvalues "
            "and that eigenvectors corresponding to distinct eigenvalues are orthogonal. "
            "Then orthogonally diagonalize the matrix A = [[2, 1, 0], [1, 2, 1], [0, 1, 2]] "
            "step by step, giving explicit eigenvalues and an orthonormal eigenbasis Q."
        ),
    },
    {
        "id": "math_calc_1",
        "category": "math",
        "prompt": (
            "Solve the initial value problem y'' - 4y' + 4y = t * exp(2t) + 8 * cos(2t) "
            "with y(0) = 1 and y'(0) = 0. Show the characteristic polynomial, the repeated "
            "root homogeneous solution, the correct trial form for undetermined coefficients "
            "accounting for resonance, and verify both initial conditions explicitly."
        ),
    },
    {
        "id": "math_graph_1",
        "category": "math",
        "prompt": (
            "State and prove the Max-Flow Min-Cut theorem using residual networks and the "
            "set of vertices reachable from the source when no augmenting path remains. "
            "Then trace Edmonds-Karp BFS augmentations on a 6-node directed graph S -> {A, B} "
            "-> {C, D} -> T with explicit capacities and identify the saturated minimum cut."
        ),
    },
    {
        "id": "math_dp_1",
        "category": "math",
        "prompt": (
            "Formulate matrix chain multiplication as a dynamic programming problem, prove "
            "its optimal substructure property, write the O(n^3) bottom-up recurrence and "
            "parenthesization recovery rule, and fill out the DP table completely for the "
            "dimension sequence [10, 30, 5, 60, 10] to obtain the exact minimum operation count."
        ),
    },
    {
        "id": "math_logic_1",
        "category": "math",
        "prompt": (
            "Solve this constraint puzzle step by step. Five engineers (A, B, C, D, E) own "
            "distinct subsystems (kernel, compiler, storage, networking, UI) and each prefers "
            "a distinct language (C, Rust, Go, Python, Zig): "
            "(1) The kernel owner uses C or Rust, and A does not work on kernel or UI. "
            "(2) B prefers Go and works on networking. "
            "(3) The storage engineer prefers Rust, and D is not on storage or compiler. "
            "(4) C works on compiler and does not use Python or C. "
            "(5) The UI engineer uses Python. "
            "Deduce the unique assignment and verify every constraint."
        ),
    },
    {
        "id": "math_game_1",
        "category": "math",
        "prompt": (
            "Consider the impartial subtraction game where players take turns removing 1, 3, "
            "or 4 stones from a heap. Compute the Sprague-Grundy nim-values g(n) for "
            "n = 0 through 15, prove by induction that g(n) is periodic with period 7, and "
            "use the Sprague-Grundy theorem to find every winning first move in the sum of "
            "two heaps of sizes 11 and 14."
        ),
    },
    {
        "id": "math_geom_1",
        "category": "math",
        "prompt": (
            "Derive the exact formula for the shortest Euclidean distance between two skew "
            "lines L1(s) = p1 + s*d1 and L2(t) = p2 + t*d2 in R^3, and show how to solve "
            "the 2x2 normal system for the closest pair of points. Compute the exact "
            "distance and closest points for L1(s) = (1, -2, 0) + s(2, 1, -1) and "
            "L2(t) = (0, 3, 4) + t(1, -1, 2)."
        ),
    },
    # --- Technical / Creative Prose (10 prompts) ---
    {
        "id": "prose_sys_1",
        "category": "prose",
        "prompt": (
            "Write a clear technical explanation of how the Raft consensus protocol ensures "
            "safety and availability in a replicated log. Cover randomized election timeouts, "
            "the log matching property, why leaders only commit entries from their current "
            "term directly, and how joint consensus prevents split-brain during membership changes."
        ),
    },
    {
        "id": "prose_comp_1",
        "category": "prose",
        "prompt": (
            "Provide an in-depth technical overview of Static Single Assignment (SSA) form "
            "in modern optimizing compilers. Explain dominance frontiers and minimal phi-node "
            "placement, illustrate how SSA simplifies sparse conditional constant propagation "
            "and dead code elimination, and describe how phi nodes are lowered before register allocation."
        ),
    },
    {
        "id": "prose_hw_1",
        "category": "prose",
        "prompt": (
            "Walk through the life of a load-dependent instruction inside a modern "
            "out-of-order superscalar CPU core. Explain branch prediction and fetch, macro-op "
            "decode, register renaming to eliminate WAR/WAW hazards, issue from reservation "
            "stations, store-to-load forwarding in the load/store queue, and in-order "
            "retirement from the reorder buffer for precise exceptions."
        ),
    },
    {
        "id": "prose_db_1",
        "category": "prose",
        "prompt": (
            "Compare Log-Structured Merge-trees (LSM-trees) and B+ trees as storage engines "
            "for SSD-backed databases. Contrast write amplification, read amplification, and "
            "space amplification under point lookups, range scans, and high-churn updates, "
            "and discuss how leveled vs. tiered compaction and Bloom filter bit budgets "
            "shift the Pareto frontier."
        ),
    },
    {
        "id": "prose_net_1",
        "category": "prose",
        "prompt": (
            "Compare TCP CUBIC and BBR congestion control in detail. Explain how loss-based "
            "algorithms interact with deep router queues to cause bufferbloat, how BBR "
            "estimates bottleneck bandwidth and minimum round-trip propagation delay via "
            "pacing cycles, and what trade-offs arise when CUBIC and BBR flows share a link."
        ),
    },
    {
        "id": "prose_rfc_1",
        "category": "prose",
        "prompt": (
            "Draft a concise engineering RFC proposing an expand-and-contract zero-downtime "
            "schema migration framework for a high-throughput billing database. Organize it "
            "into Context, Goals & Non-Goals, Phased Rollout (dual-write, chunked backfill, "
            "shadow reads, cutover), Checksum Verification, and Automated Rollback Criteria."
        ),
    },
    {
        "id": "prose_hist_1",
        "category": "prose",
        "prompt": (
            "Write a compelling historical essay explaining how eighteenth-century maritime "
            "navigation solved the longitude problem. Contrast John Harrison's precision "
            "marine chronometers (H1 through H4) with Tobias Mayer and Nevil Maskelyne's "
            "lunar-distance method, and discuss how both shaped modern global timekeeping."
        ),
    },
    {
        "id": "prose_scifi_1",
        "category": "prose",
        "prompt": (
            "Write the opening three paragraphs of a grounded hard science-fiction story "
            "aboard an automated optical-relay station orbiting Europa. Focus on the quiet "
            "shift routine of a telemetry technician calibrating laser pointing mirrors who "
            "notices a repeating 14-millisecond timestamp anomaly in packets arriving from "
            "the Jovian shadow."
        ),
    },
    {
        "id": "prose_nature_1",
        "category": "prose",
        "prompt": (
            "Write a vivid, carefully observed descriptive essay following a temperate "
            "coastal rainforest from dawn sea fog through midday rain to twilight. Highlight "
            "how Sitka spruce canopies intercept mist, how decaying nurse logs anchor new "
            "saplings, and how tannin-stained creeks meet the rising evening tide."
        ),
    },
    {
        "id": "prose_phil_1",
        "category": "prose",
        "prompt": (
            "Write a structured Socratic dialogue between two urban transit planners—Elena, "
            "an operations researcher, and Marcus, a civic ethicist—debating whether an "
            "autonomous municipal bus fleet should optimize for minimum citywide mean "
            "commute time or strictly bounded worst-case wait times in outer-ring districts."
        ),
    },
)

TRAIN_PROMPTS: tuple[str, ...] = tuple(spec["prompt"] for spec in TRAIN_PROMPT_SPECS)
TRAIN_CATEGORIES: tuple[str, ...] = tuple(spec["category"] for spec in TRAIN_PROMPT_SPECS)


def _ensure_upstream_on_path() -> None:
    upstream = str(LOCAL / "upstream")
    if upstream not in sys.path:
        sys.path.insert(0, upstream)


def _resolve_drafter_path(drafter_spec: str | Path | None = "default") -> Path:
    if drafter_spec is None:
        drafter_spec = "default"
    spec_s = str(drafter_spec)
    if spec_s in DRAFTER_FILES:
        return LOCAL / "drafter" / DRAFTER_FILES[spec_s]
    p = Path(spec_s).expanduser()
    if p.exists():
        return p
    cand = LOCAL / "drafter" / spec_s
    if cand.exists():
        return cand
    raise FileNotFoundError(f"drafter weights not found: {drafter_spec!r}")


def _split_prompts_stratified(
    categories: Sequence[str],
    val_fraction: float = 0.2,
) -> tuple[list[int], list[int]]:
    """Deterministic prompt-level stratified train/val split (zero prompt leakage)."""
    n = len(categories)
    if n < 2 or val_fraction <= 0.0:
        return list(range(n)), []
    by_cat: dict[str, list[int]] = {}
    for idx, cat in enumerate(categories):
        by_cat.setdefault(str(cat), []).append(idx)

    val_set: set[int] = set()
    for idxs in by_cat.values():
        k = len(idxs)
        if k < 2:
            continue
        n_val = max(1, int(round(k * val_fraction)))
        n_val = min(n_val, k - 1)
        # Pick evenly spaced prompts inside each category so sub-domains stay balanced.
        step = k / n_val
        for j in range(n_val):
            pick = min(k - 1, int(round((j + 1) * step)) - 1)
            val_set.add(idxs[pick])

    if not val_set:
        val_set.add(n - 1)
    train_idx = [i for i in range(n) if i not in val_set]
    val_idx = sorted(val_set)
    return train_idx, val_idx


def _file_fingerprint(path: Path) -> str:
    st = path.stat()
    raw = f"{path.resolve()}:{st.st_size}:{int(st.st_mtime_ns)}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Stage 3 helpers (drop-in linear & LoRA wrappers matching `_QLinear`)
# ---------------------------------------------------------------------------


class _DenseLinear:
    """Drop-in replacement for `_QLinear` executing fast FP16/BF16 matmul.

    Matches `_QLinear`'s callable contract `lin(x, out_dtype=mx.float32)` and
    `.quantized` attribute so `DSparkDrafterMLX` and
    `m5_decode.compiled_linear_rollout` work with zero changes.
    """

    def __init__(self, weight, *, compute_dtype=None, default_out_dtype=None):
        import mlx.core as mx

        self.compute_dtype = mx.float16 if compute_dtype is None else compute_dtype
        self._default_out_dtype = (
            mx.float32 if default_out_dtype is None else default_out_dtype
        )
        self.w = mx.contiguous(weight.astype(self.compute_dtype))
        self.quantized = False

    def __call__(self, x, out_dtype=None):
        target_dtype = self._default_out_dtype if out_dtype is None else out_dtype
        xh = x if x.dtype == self.compute_dtype else x.astype(self.compute_dtype)
        y = xh @ self.w.T
        return y if y.dtype == target_dtype else y.astype(target_dtype)


class _QuantLinear:
    """Drop-in replacement for `_QLinear` executing quantized 4/8-bit matmul (zero latency overhead)."""

    def __init__(self, weight, *, bits: int = 8, group_size: int = 64, compute_dtype=None):
        import mlx.core as mx

        self.compute_dtype = mx.bfloat16 if compute_dtype is None else compute_dtype
        self._default_out_dtype = mx.float32
        self.bits = int(bits)
        self.group_size = int(group_size)
        wq, sc, bi = mx.quantize(
            weight.astype(self.compute_dtype), group_size=self.group_size, bits=self.bits
        )
        self.w = wq
        self.scales = sc
        self.biases = bi
        self.quantized = True

    def __call__(self, x, out_dtype=None):
        import mlx.core as mx

        target_dtype = self._default_out_dtype if out_dtype is None else out_dtype
        xb = x if x.dtype == self.compute_dtype else x.astype(self.compute_dtype)
        y = mx.quantized_matmul(
            xb,
            self.w,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )
        return y if y.dtype == target_dtype else y.astype(target_dtype)


class _LoRAQLinear:
    """Wraps a frozen `_QLinear` with a tiny BF16 low-rank residual `scale * (x @ A.T) @ B.T`."""

    def __init__(self, base, lora_a, lora_b, *, scale: float = 1.0, compute_dtype=None):
        import mlx.core as mx

        self.base = base
        self.compute_dtype = mx.bfloat16 if compute_dtype is None else compute_dtype
        self._default_out_dtype = mx.float32
        self.a = mx.contiguous(lora_a.astype(self.compute_dtype))  # [r, in_dim]
        self.b = mx.contiguous(lora_b.astype(self.compute_dtype))  # [out_dim, r]
        self.scale = float(scale)
        self.quantized = getattr(base, "quantized", False)

    def __call__(self, x, out_dtype=None):
        target_dtype = self._default_out_dtype if out_dtype is None else out_dtype
        y = self.base(x, out_dtype=target_dtype)
        xb = x if x.dtype == self.compute_dtype else x.astype(self.compute_dtype)
        delta = ((xb @ self.a.T) @ self.b.T) * self.scale
        return y + (delta if delta.dtype == target_dtype else delta.astype(target_dtype))


def _unpack_linear_f32(lin):
    """Dequantize `_QLinear`, `_DenseLinear`, or `_LoRAQLinear` into dense `float32 [out, in]`."""
    import mlx.core as mx

    if isinstance(lin, _LoRAQLinear):
        base_w = _unpack_linear_f32(lin.base)
        delta = (lin.b.astype(mx.float32) @ lin.a.astype(mx.float32)) * lin.scale
        return base_w + delta
    if getattr(lin, "quantized", False):
        return mx.dequantize(
            lin.w,
            lin.scales,
            lin.biases,
            group_size=lin.group_size,
            bits=lin.bits,
        ).astype(mx.float32)
    return lin.w.astype(mx.float32)


def _infer_linear_dims(lin) -> tuple[int, int]:
    """Return `(out_dim, in_dim)` for `_QLinear`, `_DenseLinear`, or `_LoRAQLinear`."""
    if isinstance(lin, _LoRAQLinear):
        return _infer_linear_dims(lin.base)
    out_dim, packed_in = int(lin.w.shape[0]), int(lin.w.shape[1])
    if getattr(lin, "quantized", False):
        return out_dim, (packed_in * 32) // int(lin.bits)
    return out_dim, packed_in


def apply_adapter(
    drafter,
    adapter_path: str | Path = DEFAULT_ADAPTER_PATH,
    *,
    head=None,
    merge_lora: bool = True,
    head_bits: int | None = 8,
    compute_dtype=None,
) -> dict[str, Any]:
    """Load a trained adapter `.safetensors` and patch `drafter` in-place.

    Replaces `drafter.rnn_proj_w`, `drafter.rnn_proj_b`, `drafter.hidden_out_w`,
    `drafter.hidden_out_b`, `drafter.fuse_weight` + `drafter.fuse_alpha`,
    `drafter.mask_embed`, `drafter.final_norm`, and `drafter.head_dflare_norm`
    (plus any optional LoRA weights on `o_proj`/`down_proj`, merged by default
    into the 4-bit weights for zero extra inference launches/FLOPs) while
    keeping exact callable compatibility with `m5_decode.compiled_linear_rollout`.
    """
    import mlx.core as mx

    path = Path(adapter_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"adapter file not found: {path}")

    loaded = mx.load(str(path), return_metadata=True)
    if isinstance(loaded, tuple):
        weights, meta = loaded
    else:
        weights, meta = loaded, {}

    head_dtype = mx.float16 if compute_dtype is None else compute_dtype
    eval_items = []

    def _build_head_lin(w):
        if head_bits in (4, 8) and int(w.shape[1]) % 64 == 0:
            lin = _QuantLinear(w, bits=int(head_bits), group_size=64)
            eval_items.extend([lin.w, lin.scales, lin.biases])
            return lin
        lin = _DenseLinear(w, compute_dtype=head_dtype)
        eval_items.append(lin.w)
        return lin

    if "rnn_proj_w" in weights:
        drafter.rnn_proj_w = _build_head_lin(weights["rnn_proj_w"])
    if "rnn_proj_b" in weights:
        drafter.rnn_proj_b = weights["rnn_proj_b"].astype(mx.float32)
        eval_items.append(drafter.rnn_proj_b)
    if "hidden_out_w" in weights:
        drafter.hidden_out_w = _build_head_lin(weights["hidden_out_w"])
    if "hidden_out_b" in weights:
        drafter.hidden_out_b = weights["hidden_out_b"].astype(mx.float32)
        eval_items.append(drafter.hidden_out_b)
    if "fuse_weight" in weights:
        fw = weights["fuse_weight"].astype(mx.float32)
        drafter.fuse_weight = fw
        drafter.fuse_alpha = mx.softmax(fw, axis=-1)
        eval_items.extend([drafter.fuse_weight, drafter.fuse_alpha])
    if "mask_embed" in weights:
        drafter.mask_embed = weights["mask_embed"].astype(mx.bfloat16)
        eval_items.append(drafter.mask_embed)
    if "final_norm" in weights:
        drafter.final_norm = weights["final_norm"].astype(mx.float32)
        eval_items.append(drafter.final_norm)
    if "head_dflare_norm" in weights:
        drafter.head_dflare_norm = weights["head_dflare_norm"].astype(mx.float32)
        eval_items.append(drafter.head_dflare_norm)

    lora_scale = float(meta.get("lora_scale", 1.0))
    lora_applied = 0
    for i in range(drafter.num_layers):
        layer = drafter.layers[i]
        for proj in ("o_proj", "down_proj"):
            ka = f"layers.{i}.{proj}.lora_a"
            kb = f"layers.{i}.{proj}.lora_b"
            if ka in weights and kb in weights:
                base = layer[proj].base if isinstance(layer[proj], _LoRAQLinear) else layer[proj]
                la = weights[ka]
                lb = weights[kb]
                if merge_lora:
                    merged_w = _unpack_linear_f32(base) + (
                        lb.astype(mx.float32) @ la.astype(mx.float32)
                    ) * lora_scale
                    if getattr(base, "quantized", False):
                        wq, sc, bi = mx.quantize(
                            merged_w.astype(mx.bfloat16),
                            group_size=base.group_size,
                            bits=base.bits,
                        )
                        base.w = wq
                        base.scales = sc
                        base.biases = bi
                        layer[proj] = base
                        eval_items.extend([wq, sc, bi])
                    else:
                        layer[proj] = _DenseLinear(
                            merged_w, compute_dtype=mx.bfloat16
                        )
                        eval_items.append(layer[proj].w)
                else:
                    wrapped = _LoRAQLinear(base, la, lb, scale=lora_scale)
                    layer[proj] = wrapped
                    eval_items.extend([wrapped.a, wrapped.b])
                lora_applied += 1

    if eval_items:
        mx.eval(*eval_items)

    # Invalidate any previously compiled `m5_decode.compiled_linear_rollout` entries
    # referencing the pre-adapter closures on `head`.
    if head is not None:
        cache = getattr(head, "_inkbench_rollout_cache", None)
        if isinstance(cache, dict):
            stale = [k for k in cache if isinstance(k, tuple) and k and k[0] == id(drafter)]
            for k in stale:
                del cache[k]

    drafter._inkbench_adapter_path = str(path)
    drafter._inkbench_adapter_meta = dict(meta)
    return {
        "path": str(path),
        "size_mb": round(path.stat().st_size / 1e6, 3),
        "lora_projections": lora_applied,
        "merge_lora": merge_lora,
        "metadata": dict(meta),
    }


# ---------------------------------------------------------------------------
# Stage 1: Teacher Trace Collection (`collect_traces`)
# ---------------------------------------------------------------------------


def _collect_one_prompt(
    m,
    ver_m,
    prompt_ids: list[int],
    *,
    tokens_per_prompt: int,
    eos: set[int],
    tap_visits: tuple[int, ...],
    prefill_chunk: int,
    drafter=None,
    score1_fn=None,
    rollouts: dict[int, Any] | None = None,
) -> tuple[list[int], np.ndarray]:
    """Decode one prompt greedily, returning `(gen_ids, taps_f16[P + G - 1, 4, 2304])`."""
    import mlx.core as mx

    from . import m5_decode

    cache = m.make_cache()
    use_spec = drafter is not None and score1_fn is not None and ver_m is not None
    if use_spec:
        drafter.reset()

    taps_chunks: list[np.ndarray] = []
    n_prompt = len(prompt_ids)
    step = prefill_chunk if (prefill_chunk and prefill_chunk > 0) else n_prompt
    first_tok: int | None = None

    try:
        start = 0
        while start < n_prompt:
            end = min(start + step, n_prompt)
            last = end >= n_prompt
            if last:
                out_mx, cache, taps_mx = m.forward_argmax(
                    prompt_ids[start:end], cache=cache, tap_visits=tap_visits
                )
                first_mx = out_mx[0, -1]
                mx.eval(first_mx, taps_mx)
                first_tok = int(first_mx.item())
            else:
                _, cache, taps_mx = m.forward_prefill_chunk(
                    prompt_ids[start:end], cache=cache, tap_visits=tap_visits
                )
                mx.eval(taps_mx, *cache.state)
            taps_chunks.append(np.asarray(taps_mx.astype(mx.float16)))
            if use_spec:
                drafter.push_context(taps_mx, start_pos=start)
                if not last:
                    mx.eval(
                        *[
                            x
                            for x in (*drafter.ctx_k, *drafter.ctx_v, drafter.f_rnn)
                            if x is not None
                        ]
                    )
            start = end

        if hasattr(cache, "trim_sliding"):
            cache.trim_sliding()
        if use_spec:
            mx.eval(drafter.f_rnn)

        assert first_tok is not None
        gen_ids: list[int] = [first_tok]
        anchor = first_tok
        ema_p1 = 0.65

        while len(gen_ids) < tokens_per_prompt and anchor not in eos:
            rem = tokens_per_prompt - len(gen_ids)
            if not use_spec or rem <= 1:
                nxt_mx, cache, taps_1 = m.forward_argmax(
                    [anchor], cache=cache, tap_visits=tap_visits
                )
                nxt_mx = nxt_mx[0, -1]
                mx.eval(nxt_mx, taps_1)
                taps_chunks.append(np.asarray(taps_1.astype(mx.float16)))
                nxt = int(nxt_mx.item())
                if use_spec:
                    drafter.push_context(taps_1, start_pos=cache.seq_len - 1)
                gen_ids.append(nxt)
                anchor = nxt
                continue

            md = min(
                m5_decode.draft_depth(ema_p1, m5_decode.MAX_DRAFT_T, drafter.block_size),
                rem - 1,
            )
            if md < 1:
                best_T = 1
                toks_mx = None
            else:
                toks_mx, probs_mx = m5_decode.propose_linear_probs(
                    drafter,
                    anchor,
                    m.embed,
                    score1_fn,
                    md,
                    trim_blen=True,
                    rollout_fn=rollouts.get(md) if rollouts else None,
                )
                mx.eval(toks_mx, probs_mx)
                p_list = probs_mx.tolist()
                if p_list:
                    ema_p1 = 0.65 * ema_p1 + 0.35 * float(p_list[0])
                best_T = m5_decode.select_linear_length(
                    p_list,
                    cache.seq_len,
                    max_T=min(m5_decode.MAX_DRAFT_T, rem),
                )

            if best_T <= 1 or toks_mx is None:
                nxt_mx, cache, taps_1 = m.forward_argmax(
                    [anchor], cache=cache, tap_visits=tap_visits
                )
                nxt_mx = nxt_mx[0, -1]
                mx.eval(nxt_mx, taps_1)
                taps_chunks.append(np.asarray(taps_1.astype(mx.float16)))
                drafter.push_context(taps_1, start_pos=cache.seq_len - 1)
                nxt = int(nxt_mx.item())
                gen_ids.append(nxt)
                anchor = nxt
                continue

            draft_list = toks_mx.tolist()[:best_T]
            draft_gpu = toks_mx[:best_T]
            block_size = len(draft_list)
            base_pos = cache.seq_len
            cache.begin_spec_verify()
            ver_preds_mx, cache, ver_taps = ver_m.forward_all_argmax(
                draft_gpu, cache=cache, tap_visits=tap_visits, tree_spec=None
            )
            preds_1d = ver_preds_mx[0]
            exact_match = (draft_gpu[1:] == preds_1d[:-1]).astype(mx.int32)
            km_mx = mx.sum(mx.cumprod(exact_match, axis=0))
            ft_mx = preds_1d[km_mx]
            mx.eval(km_mx, ft_mx, ver_taps)
            k_match = int(km_mx.item())
            raw = draft_list[1 : k_match + 1] + [int(ft_mx.item())]

            chunk: list[int] = []
            for tok_id in raw:
                if len(gen_ids) + len(chunk) >= tokens_per_prompt:
                    break
                chunk.append(int(tok_id))
                if tok_id in eos:
                    break
            k_commit = min(k_match + 1, len(chunk))
            cache.commit_spec_verify(k_commit, block_size)
            committed_taps = ver_taps[:k_commit]
            taps_chunks.append(np.asarray(committed_taps.astype(mx.float16)))
            drafter.push_context(committed_taps, start_pos=base_pos)
            gen_ids.extend(chunk)
            if chunk:
                anchor = chunk[-1]
    finally:
        if cache is not None and hasattr(cache, "close"):
            cache.close()

    taps = np.concatenate(taps_chunks, axis=0).astype(np.float16, copy=False)
    expected_rows = len(prompt_ids) + len(gen_ids) - 1
    if taps.shape[0] != expected_rows:
        raise RuntimeError(
            f"tap alignment mismatch: got {taps.shape[0]} rows, expected {expected_rows}"
        )
    return gen_ids, taps


def _embed_unique_tokens(embed_fn, unique_ids: np.ndarray, chunk_size: int = 512) -> np.ndarray:
    import mlx.core as mx

    if unique_ids.size == 0:
        return np.zeros((0, 2304), dtype=np.float16)
    pieces: list[np.ndarray] = []
    for start in range(0, int(unique_ids.size), chunk_size):
        sub = unique_ids[start : start + chunk_size]
        emb = embed_fn(mx.array(sub, dtype=mx.int32))[0].astype(mx.float16)
        mx.eval(emb)
        pieces.append(np.asarray(emb))
    return np.concatenate(pieces, axis=0)


def collect_traces(
    target=None,
    tokenizer=None,
    *,
    prompts: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    tokens_per_prompt: int = 256,
    out_path: str | Path = DEFAULT_TRACES_PATH,
    drafter=None,
    drafter_name: str = "default",
    use_speculative: bool = True,
    prefill_chunk: int = 256,
    chat: bool = True,
    direct: bool = False,
    eos_ids: set[int] | Sequence[int] | None = None,
    tap_visits: tuple[int, ...] = DEFAULT_TAP_VISITS,
    model_path: str | Path | None = None,
    shortlist_limit: int = DEFAULT_SHORTLIST_LIMIT,
    verbose: bool = True,
) -> dict[str, Any]:
    """Collect exact target token trajectories and 4-layer hidden taps on `TRAIN_PROMPTS`.

    Saves a compact, pickle-free `.npz` dataset to `out_path` containing:
      - `prompt_offsets`, `all_prompt_ids`
      - `gen_offsets`, `all_gen_ids`
      - `taps_offsets`, `all_taps` (`float16 [sum(P + G - 1), 4, 2304]`)
      - `anchor_prompt_idx`, `anchor_pos`, `anchor_ids`, `target_ids` (`[N, 7]`)
      - `unique_tok_ids`, `unique_tok_embeds` (`float16 [U, 2304]`)
      - `categories`, `tap_visits`
    """
    _ensure_upstream_on_path()
    import mlx.core as mx
    from runtime_mlx.inkling.generate import _unwrap_model
    from runtime_mlx.runtime import Runtime, _eos_ids, encode_prompt

    from . import display, exact, m5_decode
    from .engine import ALLOCATOR_CACHE_BYTES

    prompt_list = list(TRAIN_PROMPTS if prompts is None else prompts)
    if categories is None:
        cat_list = (
            list(TRAIN_CATEGORIES[: len(prompt_list)])
            if prompts is None
            else ["custom"] * len(prompt_list)
        )
    else:
        cat_list = [str(c) for c in categories]
    if len(cat_list) != len(prompt_list):
        raise ValueError("categories length must match prompts length")

    mx.set_cache_limit(ALLOCATOR_CACHE_BYTES)
    loaded_rt = None
    if target is not None and tokenizer is None:
        from mlx_lm.utils import load_tokenizer

        tok_dir = Path(model_path) if model_path is not None else LOCAL / "weights"
        if not (tok_dir / "tokenizer.json").exists():
            tok_dir = LOCAL / "weights"
        tokenizer = load_tokenizer(tok_dir)

    if target is None or tokenizer is None:
        weights_dir = Path(model_path) if model_path is not None else LOCAL / "weights"
        if (weights_dir / "meta.json").is_file():
            from mlx_lm.utils import load_tokenizer
            from runtime_mlx.inkling.drafter import DSparkDrafterMLX, resolve_drafter_files

            from .fast_model import FastModel

            if target is None:
                target = FastModel.load(
                    weights_dir, original_weights_dir=LOCAL / "weights", exact_rows=True
                )
            if tokenizer is None:
                tok_dir = weights_dir if (weights_dir / "tokenizer.json").exists() else LOCAL / "weights"
                tokenizer = load_tokenizer(tok_dir)
            if use_speculative and drafter is None:
                w_p, c_p = resolve_drafter_files(
                    _resolve_drafter_path(drafter_name),
                    fallback_config=LOCAL / "weights" / "config.json",
                )
                drafter = DSparkDrafterMLX(w_p, c_p)
        else:
            d_path = (
                _resolve_drafter_path(drafter_name)
                if (use_speculative and drafter is None)
                else None
            )
            loaded_rt = Runtime.load(weights_dir, drafter=d_path, codec="full")
            if target is None:
                target = loaded_rt.model
            if tokenizer is None:
                tokenizer = loaded_rt.tokenizer
            if drafter is None and loaded_rt.drafter is not None:
                drafter = loaded_rt.drafter

    m = _unwrap_model(target)
    if eos_ids is None:
        eos = _eos_ids(tokenizer) or {200006}
    else:
        eos = {int(x) for x in eos_ids}

    ver_m = None
    score1_fn = None
    rollouts = None
    if use_speculative and drafter is not None:
        try:
            is_fast_model = hasattr(m, "fast_dir") or type(m).__name__ == "FastModel"
            ver_m = m if is_fast_model else exact.build(target, mx)
            sl_ids = m5_decode.shortlist_subset(drafter, shortlist_limit)
            score1_fn = m5_decode.linear_head_prob1(m.lm_head, sl_ids)
            rollouts = {
                d: m5_decode.compiled_linear_rollout(drafter, m.lm_head, sl_ids, d)
                for d in (3, 5, 7)
                if d <= drafter.block_size - 1
            }
            if verbose:
                kind = "FastModel" if is_fast_model else "PackedModel"
                print(
                    f"[collect] using bit-exact {kind} speculative verifier "
                    f"(shortlist={shortlist_limit})",
                    flush=True,
                )
        except Exception as exc:
            if verbose:
                print(
                    f"[collect] exact verifier unavailable ({exc}); falling back to serial",
                    flush=True,
                )
            ver_m = None

    t0 = time.perf_counter()
    prompt_ids_list: list[np.ndarray] = []
    gen_ids_list: list[np.ndarray] = []
    taps_list: list[np.ndarray] = []
    anchor_prompt_idx: list[np.ndarray] = []
    anchor_pos_list: list[np.ndarray] = []
    anchor_ids_list: list[np.ndarray] = []
    target_ids_list: list[np.ndarray] = []
    per_prompt: list[dict[str, Any]] = []

    old_wire = mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    try:
        for p_idx, (text, cat) in enumerate(zip(prompt_list, cat_list)):
            tp0 = time.perf_counter()
            p_ids = encode_prompt(tokenizer, text, chat=chat)
            if direct:
                p_ids = display.answer_prefix(p_ids)
            g_ids, taps = _collect_one_prompt(
                m,
                ver_m,
                p_ids,
                tokens_per_prompt=tokens_per_prompt,
                eos=eos,
                tap_visits=tap_visits,
                prefill_chunk=prefill_chunk,
                drafter=drafter if ver_m is not None else None,
                score1_fn=score1_fn,
                rollouts=rollouts,
            )
            p_arr = np.asarray(p_ids, dtype=np.int32)
            g_arr = np.asarray(g_ids, dtype=np.int32)
            full = np.concatenate([p_arr, g_arr], axis=0)
            prompt_ids_list.append(p_arr)
            gen_ids_list.append(g_arr)
            taps_list.append(taps)

            n_samp = max(0, int(g_arr.size) - 7)
            if n_samp > 0:
                positions = np.arange(p_arr.size, p_arr.size + n_samp, dtype=np.int32)
                anc = full[positions]
                tgt = np.stack([full[positions + s] for s in range(1, 8)], axis=1).astype(
                    np.int32
                )
                anchor_prompt_idx.append(np.full((n_samp,), p_idx, dtype=np.int32))
                anchor_pos_list.append(positions)
                anchor_ids_list.append(anc)
                target_ids_list.append(tgt)

            dt = time.perf_counter() - tp0
            tps = len(g_ids) / dt if dt > 0 else 0.0
            per_prompt.append(
                {
                    "idx": p_idx,
                    "category": cat,
                    "prompt_tokens": len(p_ids),
                    "gen_tokens": len(g_ids),
                    "samples": n_samp,
                    "elapsed_s": round(dt, 2),
                    "tps": round(tps, 2),
                }
            )
            if verbose:
                print(
                    f"[collect] {p_idx + 1:2d}/{len(prompt_list)} ({cat:5s}) "
                    f"P={len(p_ids):3d} G={len(g_ids):3d} samples={n_samp:3d} "
                    f"{tps:5.1f} tok/s ({dt:.1f}s)",
                    flush=True,
                )
            gc.collect()
            mx.clear_cache()

        all_prompt_ids = (
            np.concatenate(prompt_ids_list, axis=0)
            if prompt_ids_list
            else np.zeros((0,), dtype=np.int32)
        )
        all_gen_ids = (
            np.concatenate(gen_ids_list, axis=0)
            if gen_ids_list
            else np.zeros((0,), dtype=np.int32)
        )
        all_taps = (
            np.concatenate(taps_list, axis=0)
            if taps_list
            else np.zeros((0, len(tap_visits), 2304), dtype=np.float16)
        )
        all_anchor_prompt_idx = (
            np.concatenate(anchor_prompt_idx, axis=0)
            if anchor_prompt_idx
            else np.zeros((0,), dtype=np.int32)
        )
        all_anchor_pos = (
            np.concatenate(anchor_pos_list, axis=0)
            if anchor_pos_list
            else np.zeros((0,), dtype=np.int32)
        )
        all_anchor_ids = (
            np.concatenate(anchor_ids_list, axis=0)
            if anchor_ids_list
            else np.zeros((0,), dtype=np.int32)
        )
        all_target_ids = (
            np.concatenate(target_ids_list, axis=0)
            if target_ids_list
            else np.zeros((0, 7), dtype=np.int32)
        )

        # Cache embeddings for every unique token in the traces (~10-15 MB in FP16) so
        # Stage 2 training does not need to load the full 5.4 GB target MoE model!
        unique_tok_ids = np.unique(
            np.concatenate([all_prompt_ids, all_gen_ids], axis=0)
        ).astype(np.int32)
        unique_tok_embeds = _embed_unique_tokens(m.embed, unique_tok_ids)
    finally:
        mx.set_wired_limit(old_wire)

    prompt_offsets = np.zeros((len(prompt_ids_list) + 1,), dtype=np.int32)
    np.cumsum([a.size for a in prompt_ids_list], out=prompt_offsets[1:])
    gen_offsets = np.zeros((len(gen_ids_list) + 1,), dtype=np.int32)
    np.cumsum([a.size for a in gen_ids_list], out=gen_offsets[1:])
    taps_offsets = np.zeros((len(taps_list) + 1,), dtype=np.int32)
    np.cumsum([a.shape[0] for a in taps_list], out=taps_offsets[1:])

    dst = Path(out_path).expanduser()
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(dst),
        prompt_offsets=prompt_offsets,
        all_prompt_ids=all_prompt_ids,
        gen_offsets=gen_offsets,
        all_gen_ids=all_gen_ids,
        taps_offsets=taps_offsets,
        all_taps=all_taps,
        anchor_prompt_idx=all_anchor_prompt_idx,
        anchor_pos=all_anchor_pos,
        anchor_ids=all_anchor_ids,
        target_ids=all_target_ids,
        unique_tok_ids=unique_tok_ids,
        unique_tok_embeds=unique_tok_embeds,
        categories=np.asarray(cat_list, dtype="U16"),
        tap_visits=np.asarray(tap_visits, dtype=np.int32),
    )

    elapsed = time.perf_counter() - t0
    size_mb = dst.stat().st_size / 1e6
    summary = {
        "path": str(dst),
        "num_prompts": len(prompt_list),
        "total_gen_tokens": int(all_gen_ids.size),
        "num_samples": int(all_anchor_ids.size),
        "unique_tokens_embedded": int(unique_tok_ids.size),
        "size_mb": round(size_mb, 2),
        "elapsed_s": round(elapsed, 2),
        "per_prompt": per_prompt,
    }
    if verbose:
        print(
            f"[collect] saved {dst} ({size_mb:.1f} MB, {summary['num_samples']} samples "
            f"across {len(prompt_list)} prompts in {elapsed:.1f}s)",
            flush=True,
        )
    if loaded_rt is not None:
        del loaded_rt
        gc.collect()
        mx.clear_cache()
    return summary


# ---------------------------------------------------------------------------
# Stage 2: Lightweight MLX Adapter & Multi-Step Distillation (`train_adapter`)
# ---------------------------------------------------------------------------


def _load_traces(path: str | Path) -> dict[str, np.ndarray]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(
            f"traces file not found: {p} (run `collect_traces` first)"
        )
    with np.load(str(p), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _resolve_anchor_embeds(
    traces: dict[str, np.ndarray],
    *,
    target=None,
    model_path: str | Path | None = None,
) -> np.ndarray:
    """Return `anchor_embeds: float16 [N_samples, 2304]` without loading full target if cached."""
    anchor_ids = traces["anchor_ids"].astype(np.int32, copy=False)
    if "unique_tok_ids" in traces and "unique_tok_embeds" in traces:
        u_ids = traces["unique_tok_ids"].astype(np.int32, copy=False)
        u_emb = traces["unique_tok_embeds"].astype(np.float16, copy=False)
        idx = np.searchsorted(u_ids, anchor_ids)
        if np.all((idx < u_ids.size) & (u_ids[np.minimum(idx, u_ids.size - 1)] == anchor_ids)):
            return u_emb[idx]

    _ensure_upstream_on_path()
    import mlx.core as mx
    from runtime_mlx.inkling.generate import _unwrap_model

    u_ids, inv = np.unique(anchor_ids, return_inverse=True)
    if target is not None:
        emb_u = _embed_unique_tokens(_unwrap_model(target).embed, u_ids.astype(np.int32))
        return emb_u[inv]

    from runtime_mlx.inkling.model import Inkling2Config, PackedEmbed
    from runtime_mlx.inkling.split import load_luts

    weights_dir = Path(model_path) if model_path is not None else LOCAL / "weights"
    if (weights_dir / "meta.json").is_file():
        from .fast_model import FastEmbed

        meta = json.loads((weights_dir / "meta.json").read_text())
        cfg_p = weights_dir / "config.json"
        if not cfg_p.exists():
            cfg_p = LOCAL / "weights" / "config.json"
        cfg = Inkling2Config.from_json(cfg_p)
        base = dict(mx.load(str(weights_dir / meta.get("base_file", "base.safetensors"))))
        embed_mod = FastEmbed(base, int(meta.get("embed_nb", 8)), cfg.rms_norm_eps)
        emb_u = _embed_unique_tokens(embed_mod, u_ids.astype(np.int32))
        del embed_mod, base
        gc.collect()
        mx.clear_cache()
        return emb_u[inv]

    cfg = Inkling2Config.from_json(weights_dir / "config.json")
    luts = load_luts(weights_dir)
    st = mx.load(str(weights_dir / "model.safetensors"))
    embed_mod = PackedEmbed(
        weights_dir, luts, st["model.embed_tokens.embed_norm.weight"], cfg.rms_norm_eps
    )
    emb_u = _embed_unique_tokens(embed_mod, u_ids.astype(np.int32))
    del embed_mod, st, luts
    gc.collect()
    mx.clear_cache()
    return emb_u[inv]


def _load_shortlist_head(
    drafter,
    *,
    target=None,
    model_path: str | Path | None = None,
    shortlist_limit: int = DEFAULT_SHORTLIST_LIMIT,
):
    """Build only the 16K 4-bit shortlist LM head (~21 MB) without loading 24 MoE layers."""
    _ensure_upstream_on_path()
    import mlx.core as mx

    from . import m5_decode, shortlist

    sl_ids = m5_decode.shortlist_subset(drafter, shortlist_limit)
    if target is not None:
        from runtime_mlx.inkling.generate import _unwrap_model

        lm_head = _unwrap_model(target).lm_head
        wq_all, sc_all, bi_all, order_sub, qbits = shortlist.build(lm_head, sl_ids)
        cap = float(lm_head.cap or drafter.softcap or 30.0)
        mx.clear_cache()
        return wq_all, sc_all, bi_all, order_sub, int(qbits), cap

    from runtime_mlx.inkling.fast_kernels import build_fast_luts
    from runtime_mlx.inkling.model import Inkling2Config, PackedLMHead
    from runtime_mlx.inkling.split import load_luts

    weights_dir = Path(model_path) if model_path is not None else LOCAL / "weights"
    if (weights_dir / "meta.json").is_file():
        from .fast_model import FastLMHead

        meta = json.loads((weights_dir / "meta.json").read_text())
        cfg_p = weights_dir / "config.json"
        if not cfg_p.exists():
            cfg_p = LOCAL / "weights" / "config.json"
        cfg = Inkling2Config.from_json(cfg_p)
        base = dict(mx.load(str(weights_dir / meta.get("base_file", "base.safetensors"))))
        head = FastLMHead(
            base,
            cfg.final_logit_softcapping,
            cfg.hidden_size,
            bits=int(meta.get("head_bits", 4)),
            gs=int(meta.get("head_gs", 64)),
            bucket_ends=meta.get("lm_head_bucket_ends", ()),
        )
        wq_all, sc_all, bi_all, order_sub, qbits = head._ensure_draft_head(
            shortlist_ids=sl_ids
        )
        cap = float(head.cap or cfg.final_logit_softcapping or 30.0)
        del head, base
        gc.collect()
        mx.clear_cache()
        return wq_all, sc_all, bi_all, order_sub, int(qbits), cap

    cfg = Inkling2Config.from_json(weights_dir / "config.json")
    luts = load_luts(weights_dir)
    fast_luts = build_fast_luts(luts)
    head = PackedLMHead(
        weights_dir, luts, fast_luts, cfg.final_logit_softcapping, cfg.hidden_size
    )
    wq_all, sc_all, bi_all, order_sub, qbits = shortlist.build(head, sl_ids)
    cap = float(head.cap or cfg.final_logit_softcapping or 30.0)
    del head, fast_luts, luts
    gc.collect()
    mx.clear_cache()
    return wq_all, sc_all, bi_all, order_sub, int(qbits), cap


def _read_raw_fuse_weight(drafter_path: Path | None, drafter):
    """Load exact pretrained `fuse_weight [4, 4]` if available, else invert `fuse_alpha`."""
    import mlx.core as mx

    if drafter_path is not None and drafter_path.is_file():
        w = mx.load(str(drafter_path))
        if "fuse_weight" in w:
            fw = w["fuse_weight"].astype(mx.float32)
            mx.eval(fw)
            return fw
    if hasattr(drafter, "fuse_weight"):
        return drafter.fuse_weight.astype(mx.float32)
    return mx.log(mx.maximum(drafter.fuse_alpha.astype(mx.float32), 1e-12))


def _build_prompt_ctx_kv_functional(drafter, taps_mx, fuse_weight=None, *, kv_dtype):
    """Differentiable batched context KV projection for layers 0..2 over `[L, 4, 2304]`."""
    import mlx.core as mx

    T = int(taps_mx.shape[0])
    kv_dim = drafter._kv_dim
    taps_f32 = taps_mx.astype(mx.float32)
    ctx_k_list = []
    ctx_v_list = []
    for i, L in enumerate(drafter.layers):
        alpha_i = (
            drafter.fuse_alpha[i]
            if fuse_weight is None
            else mx.softmax(fuse_weight[i], axis=-1)
        )
        mixed = mx.sum(taps_f32 * alpha_i[None, :, None], axis=1)
        ctx = mx.fast.rms_norm(mixed, L["dflare_norm"], drafter.eps)
        kv = L["kv_ctx_proj"](ctx, out_dtype=mx.bfloat16)
        k = kv[:, :kv_dim].reshape(1, T, drafter.num_kv_heads, drafter.head_dim)
        v = (
            kv[:, kv_dim:]
            .reshape(1, T, drafter.num_kv_heads, drafter.head_dim)
            .transpose(0, 2, 1, 3)
            .astype(kv_dtype)
        )
        k = mx.fast.rms_norm(k, L["k_norm_ctx"], drafter.eps).transpose(0, 2, 1, 3)
        k = mx.fast.rope(
            k,
            drafter.head_dim,
            traditional=False,
            base=drafter.rope_theta,
            scale=1.0,
            offset=0,
        ).astype(kv_dtype)
        ctx_k_list.append(k)
        ctx_v_list.append(v)
    return ctx_k_list, ctx_v_list


def _differentiable_gqa_sdpa(q, k, v, *, scale: float, mask=None):
    """Explicit, VJP-safe grouped-query SDPA.

    q: [B, Hq, Lq, D]; k, v: [B, Hkv, Lk, D] with Hq % Hkv == 0.
    `mask` may be None, "causal" (bottom-right aligned, as in MLX), a boolean
    array (True = keep) or an additive array broadcastable to [B, Hq, Lq, Lk].
    Works for any Lq >= 1.
    """
    import mlx.core as mx

    n_q, n_kv = q.shape[1], k.shape[1]
    if n_q != n_kv:
        if n_q % n_kv:
            raise ValueError(f"GQA requires Hq % Hkv == 0, got {n_q} and {n_kv}")
        rep = n_q // n_kv
        k = mx.repeat(k, rep, axis=1)
        v = mx.repeat(v, rep, axis=1)
    scores = mx.matmul(q, k.swapaxes(-1, -2)) * scale
    if mask is not None:
        if isinstance(mask, str):
            if mask != "causal":
                raise ValueError(f"unsupported mask mode {mask!r}")
            l_q, l_k = q.shape[2], k.shape[2]
            q_idx = mx.arange(l_k - l_q, l_k)[:, None]
            k_idx = mx.arange(l_k)[None, :]
            scores = mx.where(q_idx >= k_idx, scores, mx.array(-mx.inf, dtype=scores.dtype))
        elif mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.array(-mx.inf, dtype=scores.dtype))
        else:
            scores = scores + mask.astype(scores.dtype)
    attn = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
    return mx.matmul(attn, v)


def _run_3layers_functional(
    drafter,
    anc_emb,
    ctx_k_list,
    ctx_v_list,
    pos: int,
    params: dict[str, Any] | None = None,
    *,
    lora_scale: float = 1.0,
    kv_dtype=None,
    differentiable_sdpa: bool = False,
):
    """Purely functional, autograd-safe 3-layer DSpark forward returning pre-norm `h[1:8]`.

    `differentiable_sdpa=True` (used by the `--train-3layers` loss) swaps
    `mx.fast.scaled_dot_product_attention` for an explicit GQA SDPA, because
    MLX's vector SDPA kernels do not emit a logsumexp and so have no VJP.
    Eval/precompute callers keep the default fused kernel unchanged.
    """
    import mlx.core as mx
    import mlx.nn as nn

    if kv_dtype is None:
        kv_dtype = mx.bfloat16
    B_len = drafter.block_size
    mask_bf16 = (
        drafter.mask_embed
        if (params is None or "mask_embed" not in params)
        else params["mask_embed"].astype(mx.bfloat16)
    )
    masks = mx.broadcast_to(mask_bf16[None, :], (B_len - 1, drafter.hidden_size))
    h = mx.concatenate([anc_emb.astype(mx.bfloat16)[None, :], masks], axis=0)
    q_dim = drafter._q_dim
    qk_dim = q_dim + drafter._kv_dim

    for i, L in enumerate(drafter.layers):
        res = h
        xn = mx.fast.rms_norm(h, L["in_ln"], drafter.eps)
        qkv = L["qkv_proj"](xn, out_dtype=mx.bfloat16)
        q = qkv[:, :q_dim].reshape(1, B_len, drafter.num_heads, drafter.head_dim)
        k = qkv[:, q_dim:qk_dim].reshape(1, B_len, drafter.num_kv_heads, drafter.head_dim)
        v = (
            qkv[:, qk_dim:]
            .reshape(1, B_len, drafter.num_kv_heads, drafter.head_dim)
            .transpose(0, 2, 1, 3)
            .astype(kv_dtype)
        )
        q = mx.fast.rope(
            mx.fast.rms_norm(q, L["q_norm"], drafter.eps).transpose(0, 2, 1, 3),
            drafter.head_dim,
            traditional=False,
            base=drafter.rope_theta,
            scale=1.0,
            offset=pos,
        ).astype(kv_dtype)
        k = mx.fast.rope(
            mx.fast.rms_norm(k, L["k_norm"], drafter.eps).transpose(0, 2, 1, 3),
            drafter.head_dim,
            traditional=False,
            base=drafter.rope_theta,
            scale=1.0,
            offset=pos,
        ).astype(kv_dtype)

        lo = max(0, pos - drafter.window) if i in drafter.local_layers else 0
        if pos > lo:
            K_all = mx.concatenate([ctx_k_list[i][:, :, lo:pos, :], k], axis=2)
            V_all = mx.concatenate([ctx_v_list[i][:, :, lo:pos, :], v], axis=2)
        else:
            K_all, V_all = k, v

        if differentiable_sdpa:
            attn_out = _differentiable_gqa_sdpa(q, K_all, V_all, scale=drafter._sdpa_scale)
        else:
            attn_out = mx.fast.scaled_dot_product_attention(
                q, K_all, V_all, scale=drafter._sdpa_scale
            )
        attn_out = (
            attn_out.transpose(0, 2, 1, 3).reshape(B_len, q_dim).astype(mx.bfloat16)
        )
        o_out = L["o_proj"](attn_out, out_dtype=mx.bfloat16)
        if params is not None:
            ka_o = f"layers.{i}.o_proj.lora_a"
            kb_o = f"layers.{i}.o_proj.lora_b"
            if ka_o in params and kb_o in params:
                delta_o = (
                    (attn_out.astype(mx.float32) @ params[ka_o].T) @ params[kb_o].T
                ) * lora_scale
                o_out = o_out + delta_o.astype(mx.bfloat16)
        h = res + o_out

        res2 = h
        mn = mx.fast.rms_norm(h, L["post_ln"], drafter.eps)
        gu = L["gate_up_proj"](mn, out_dtype=mx.bfloat16)
        g, u = mx.split(gu, 2, axis=-1)
        mlp_in = nn.silu(g) * u
        d_out = L["down_proj"](mlp_in, out_dtype=mx.bfloat16)
        if params is not None:
            ka_d = f"layers.{i}.down_proj.lora_a"
            kb_d = f"layers.{i}.down_proj.lora_b"
            if ka_d in params and kb_d in params:
                delta_d = (
                    (mlp_in.astype(mx.float32) @ params[ka_d].T) @ params[kb_d].T
                ) * lora_scale
                d_out = d_out + delta_d.astype(mx.bfloat16)
        h = res2 + d_out

    return h[1:]  # [7, 2304] pre-final_norm


def _precompute_hidden_states(
    drafter,
    traces: dict[str, np.ndarray],
    anchor_embeds: np.ndarray,
    *,
    cache_path: Path | None = None,
    cache_tag: str = "",
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen 3 DSpark layers once over every trace position.

    Projects each prompt's context KV in a single batched pass per layer, then
    evaluates pre-`final_norm` `h_raw[1:8]` for every anchor position.
    Returns `(h_raw[N, 7, 2304] float16, taps_anchor[N, 4, 2304] float16)`.
    """
    import mlx.core as mx

    n_samples = int(traces["anchor_ids"].size)
    if cache_path is not None and cache_path.is_file():
        try:
            with np.load(str(cache_path), allow_pickle=False) as z:
                saved_tag = str(z["cache_tag"].item()) if "cache_tag" in z.files else ""
                if (
                    saved_tag == cache_tag
                    and "h_raw" in z.files
                    and "taps_anchor" in z.files
                    and z["h_raw"].shape == (n_samples, 7, drafter.hidden_size)
                ):
                    if verbose:
                        print(
                            f"[precompute] loaded cached h_raw from {cache_path} "
                            f"({n_samples} samples)",
                            flush=True,
                        )
                    return z["h_raw"], z["taps_anchor"]
        except Exception:
            pass

    t0 = time.perf_counter()
    h_raw = np.empty((n_samples, 7, drafter.hidden_size), dtype=np.float16)
    taps_anchor = np.empty((n_samples, 4, drafter.hidden_size), dtype=np.float16)

    prompt_offsets = traces["prompt_offsets"]
    taps_offsets = traces["taps_offsets"]
    all_taps = traces["all_taps"]
    anchor_prompt_idx = traces["anchor_prompt_idx"]
    anchor_pos = traces["anchor_pos"]
    n_prompts = int(prompt_offsets.size) - 1

    by_prompt: list[list[int]] = [[] for _ in range(n_prompts)]
    for s_idx in range(n_samples):
        by_prompt[int(anchor_prompt_idx[s_idx])].append(s_idx)

    for p_idx in range(n_prompts):
        s_indices = by_prompt[p_idx]
        if not s_indices:
            continue
        s_indices.sort(key=lambda idx: int(anchor_pos[idx]))
        t_lo = int(taps_offsets[p_idx])
        t_hi = int(taps_offsets[p_idx + 1])
        taps_p = all_taps[t_lo:t_hi]
        max_pos = max(int(anchor_pos[idx]) for idx in s_indices)

        # Single batched context KV projection for the entire prompt (exact match to push_context).
        ctx_k, ctx_v = _build_prompt_ctx_kv_functional(
            drafter, mx.array(taps_p[:max_pos]), fuse_weight=None, kv_dtype=mx.float16
        )
        mx.eval(*ctx_k, *ctx_v)

        pending_idx: list[int] = []
        pending_h: list[Any] = []
        for s_idx in s_indices:
            pos = int(anchor_pos[s_idx])
            taps_anchor[s_idx] = taps_p[pos - 1]
            h_pre = _run_3layers_functional(
                drafter,
                mx.array(anchor_embeds[s_idx]),
                ctx_k,
                ctx_v,
                pos,
                params=None,
                kv_dtype=mx.float16,
            ).astype(mx.float16)
            pending_idx.append(s_idx)
            pending_h.append(h_pre)

            if len(pending_h) >= 16:
                stacked = mx.stack(pending_h, axis=0)
                mx.eval(stacked)
                arr = np.asarray(stacked)
                for k, out_i in enumerate(pending_idx):
                    h_raw[out_i] = arr[k]
                pending_idx.clear()
                pending_h.clear()

        if pending_h:
            stacked = mx.stack(pending_h, axis=0)
            mx.eval(stacked)
            arr = np.asarray(stacked)
            for k, out_i in enumerate(pending_idx):
                h_raw[out_i] = arr[k]
        mx.clear_cache()

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[precompute] computed h_raw for {n_samples} samples in {elapsed:.1f}s "
            f"({h_raw.nbytes / 1e6:.1f} MB)",
            flush=True,
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(cache_path),
            h_raw=h_raw,
            taps_anchor=taps_anchor,
            cache_tag=np.asarray(cache_tag, dtype="U64"),
        )
    return h_raw, taps_anchor


def _head_multistep_loss(
    params: dict[str, Any],
    h_raw,
    taps_anchor,
    anchor_ids,
    target_ids,
    target_short,
    target_mask,
    *,
    markov_w1,
    wq_all,
    sc_head,
    bi_head,
    order_sub,
    qbits: int,
    cap: float,
    eps: float,
    markov_rank: int,
    step_weights: tuple[float, ...],
    ss_use_pred=None,
):
    """Exact 7-step Markov RNN forward + weighted 16K-shortlist CE loss."""
    import mlx.core as mx
    import mlx.nn as nn

    B = int(anchor_ids.shape[0])
    head_dtype = sc_head.dtype

    h = mx.fast.rms_norm(h_raw.astype(mx.float32), params["final_norm"], eps)  # [B, 7, 2304]
    alpha_head = mx.softmax(params["fuse_weight"][3], axis=-1)  # [4]
    mixed = mx.sum(taps_anchor.astype(mx.float32) * alpha_head[None, :, None], axis=1)
    f_rnn = mx.fast.rms_norm(mixed, params["head_dflare_norm"], eps)  # [B, 2304]

    state = mx.zeros((B, markov_rank), dtype=mx.float32)
    prev_tok = anchor_ids
    rpw = params["rnn_proj_w"]
    rpb = params["rnn_proj_b"][None, :]
    how = params["hidden_out_w"]
    hob = params["hidden_out_b"][None, :]

    total_ce = mx.array(0.0, dtype=mx.float32)
    total_w = mx.array(0.0, dtype=mx.float32)

    for s_idx in range(7):
        prev_emb = mx.stop_gradient(markov_w1(prev_tok))  # [B, 256] float32
        h_s = h[:, s_idx, :]  # [B, 2304]
        inp = mx.concatenate([state, prev_emb, h_s, f_rnn], axis=-1)  # [B, 5120]
        proj = inp @ rpw.T + rpb  # [B, 768]
        gate_raw, cand_raw, out_raw = mx.split(proj, 3, axis=-1)
        gate = mx.sigmoid(gate_raw)
        state = gate * state + (1.0 - gate) * mx.tanh(cand_raw)
        latent = mx.tanh(out_raw)
        delta_h = latent @ how.T + hob  # [B, 2304]
        h_pred = h_s + delta_h

        scores = mx.quantized_matmul(
            h_pred.astype(head_dtype),
            wq_all,
            sc_head,
            bi_head,
            transpose=True,
            group_size=64,
            bits=qbits,
        ).astype(mx.float32)
        logits = mx.tanh(scores / cap) * cap if cap > 0.0 else scores

        ce_s = nn.losses.cross_entropy(logits, target_short[:, s_idx], reduction="none")
        w_s = target_mask[:, s_idx] * float(step_weights[s_idx])
        total_ce = total_ce + mx.sum(ce_s * w_s)
        total_w = total_w + mx.sum(w_s)

        if s_idx < 6:
            tf_next = target_ids[:, s_idx]
            if ss_use_pred is not None:
                pred_ord = mx.stop_gradient(mx.argmax(logits, axis=-1).astype(mx.int32))
                pred_tok = order_sub[pred_ord]
                prev_tok = mx.where(ss_use_pred[:, s_idx], pred_tok, tf_next)
            else:
                prev_tok = tf_next

    return total_ce / mx.maximum(total_w, 1.0)


def _anchor_l2_loss(params: dict[str, Any], orig_params: dict[str, Any], anchor_l2: float):
    import mlx.core as mx

    if anchor_l2 <= 0.0:
        return mx.array(0.0, dtype=mx.float32)
    acc = mx.array(0.0, dtype=mx.float32)
    for k, v in params.items():
        diff = v - orig_params[k]
        acc = acc + mx.sum(diff * diff)
    return (0.5 * float(anchor_l2)) * acc


def _evaluate_head_metrics(
    params: dict[str, Any],
    indices: np.ndarray,
    h_raw_all: np.ndarray,
    taps_anchor_all: np.ndarray,
    anchor_ids_all: np.ndarray,
    target_ids_all: np.ndarray,
    target_short_all: np.ndarray,
    target_mask_all: np.ndarray,
    sample_categories: list[str],
    *,
    markov_w1,
    wq_all,
    sc_eval,
    bi_eval,
    order_sub,
    qbits: int,
    cap: float,
    eps: float,
    markov_rank: int,
    step_weights: tuple[float, ...],
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compute teacher-forced CE + top-1 acc[1..7] AND autoregressive greedy acceptance length."""
    import mlx.core as mx
    import mlx.nn as nn

    n = int(indices.size)
    if n == 0:
        return {
            "val_ce": 0.0,
            "tf_acc": [0.0] * 7,
            "ar_acc": [0.0] * 7,
            "ar_mean_accept": 0.0,
            "shortlist_cov": 0.0,
            "n_samples": 0,
            "by_category": {},
        }

    head_dtype = sc_eval.dtype
    rpw = params["rnn_proj_w"]
    rpb = params["rnn_proj_b"][None, :]
    how = params["hidden_out_w"]
    hob = params["hidden_out_b"][None, :]
    final_norm = params["final_norm"]
    head_dflare_norm = params["head_dflare_norm"]
    alpha_head = mx.softmax(params["fuse_weight"][3], axis=-1)

    per_sample_ce = np.zeros((n,), dtype=np.float32)
    per_sample_w = np.zeros((n,), dtype=np.float32)
    tf_hits = np.zeros((n, 7), dtype=np.bool_)
    ar_hits = np.zeros((n, 7), dtype=np.bool_)
    cov_sum = 0.0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sub = indices[start:end]
        B = end - start

        h_raw_b = mx.array(h_raw_all[sub])
        taps_b = mx.array(taps_anchor_all[sub])
        anc_b = mx.array(anchor_ids_all[sub], dtype=mx.int32)
        tgt_ids_b = mx.array(target_ids_all[sub], dtype=mx.int32)
        tgt_short_b = mx.array(target_short_all[sub], dtype=mx.int32)
        tgt_mask_b = mx.array(target_mask_all[sub], dtype=mx.float32)

        h = mx.fast.rms_norm(h_raw_b.astype(mx.float32), final_norm, eps)
        mixed = mx.sum(taps_b.astype(mx.float32) * alpha_head[None, :, None], axis=1)
        f_rnn = mx.fast.rms_norm(mixed, head_dflare_norm, eps)

        # Pass A: teacher-forced CE + per-step accuracy
        st_tf = mx.zeros((B, markov_rank), dtype=mx.float32)
        prev_tf = anc_b
        ce_acc = mx.zeros((B,), dtype=mx.float32)
        w_acc = mx.zeros((B,), dtype=mx.float32)
        tf_match_list = []

        # Pass B: autoregressive rollout exact match (direct speculative acceptance proxy!)
        st_ar = mx.zeros((B, markov_rank), dtype=mx.float32)
        prev_ar = anc_b
        ar_match_list = []

        for s_idx in range(7):
            h_s = h[:, s_idx, :]

            # Teacher-forced step
            emb_tf = markov_w1(prev_tf)
            proj_tf = mx.concatenate([st_tf, emb_tf, h_s, f_rnn], axis=-1) @ rpw.T + rpb
            g_t, c_t, o_t = mx.split(proj_tf, 3, axis=-1)
            st_tf = mx.sigmoid(g_t) * st_tf + (1.0 - mx.sigmoid(g_t)) * mx.tanh(c_t)
            hp_tf = h_s + (mx.tanh(o_t) @ how.T + hob)
            sc_tf = mx.quantized_matmul(
                hp_tf.astype(head_dtype),
                wq_all,
                sc_eval,
                bi_eval,
                transpose=True,
                group_size=64,
                bits=qbits,
            ).astype(mx.float32)
            lg_tf = mx.tanh(sc_tf / cap) * cap if cap > 0.0 else sc_tf
            ce_s = nn.losses.cross_entropy(lg_tf, tgt_short_b[:, s_idx], reduction="none")
            w_s = tgt_mask_b[:, s_idx] * float(step_weights[s_idx])
            ce_acc = ce_acc + ce_s * w_s
            w_acc = w_acc + w_s
            pred_tf = order_sub[mx.argmax(lg_tf, axis=-1).astype(mx.int32)]
            tf_match_list.append(pred_tf == tgt_ids_b[:, s_idx])
            if s_idx < 6:
                prev_tf = tgt_ids_b[:, s_idx]

            # Autoregressive rollout step (identical at s_idx == 0!)
            if s_idx == 0:
                st_ar = st_tf
                pred_ar = pred_tf
                ar_match_list.append(tf_match_list[0])
            else:
                emb_ar = markov_w1(prev_ar)
                proj_ar = mx.concatenate([st_ar, emb_ar, h_s, f_rnn], axis=-1) @ rpw.T + rpb
                g_a, c_a, o_a = mx.split(proj_ar, 3, axis=-1)
                st_ar = mx.sigmoid(g_a) * st_ar + (1.0 - mx.sigmoid(g_a)) * mx.tanh(c_a)
                hp_ar = h_s + (mx.tanh(o_a) @ how.T + hob)
                sc_ar = mx.quantized_matmul(
                    hp_ar.astype(head_dtype),
                    wq_all,
                    sc_eval,
                    bi_eval,
                    transpose=True,
                    group_size=64,
                    bits=qbits,
                ).astype(mx.float32)
                lg_ar = mx.tanh(sc_ar / cap) * cap if cap > 0.0 else sc_ar
                pred_ar = order_sub[mx.argmax(lg_ar, axis=-1).astype(mx.int32)]
                ar_match_list.append(pred_ar == tgt_ids_b[:, s_idx])
            prev_ar = pred_ar

        tf_m = mx.stack(tf_match_list, axis=1)
        ar_m = mx.stack(ar_match_list, axis=1)
        mx.eval(ce_acc, w_acc, tf_m, ar_m)
        per_sample_ce[start:end] = np.asarray(ce_acc)
        per_sample_w[start:end] = np.asarray(w_acc)
        tf_hits[start:end] = np.asarray(tf_m)
        ar_hits[start:end] = np.asarray(ar_m)
        cov_sum += float(target_mask_all[sub].mean()) * B

    val_ce = float(per_sample_ce.sum() / max(float(per_sample_w.sum()), 1.0))
    ar_prefix = np.cumprod(ar_hits.astype(np.int32), axis=1).sum(axis=1)

    by_cat: dict[str, dict[str, Any]] = {}
    cats_arr = np.asarray([sample_categories[int(i)] for i in indices])
    for cat in sorted(set(cats_arr.tolist())):
        m_cat = cats_arr == cat
        w_cat = float(per_sample_w[m_cat].sum())
        by_cat[cat] = {
            "n_samples": int(m_cat.sum()),
            "val_ce": round(float(per_sample_ce[m_cat].sum() / max(w_cat, 1.0)), 4),
            "ar_mean_accept": round(float(ar_prefix[m_cat].mean()), 4),
            "step1_acc": round(float(tf_hits[m_cat, 0].mean()), 4),
            "step3_acc": round(float(ar_hits[m_cat, 2].mean()), 4),
        }

    return {
        "val_ce": round(val_ce, 5),
        "tf_acc": [round(float(x), 4) for x in tf_hits.mean(axis=0).tolist()],
        "ar_acc": [round(float(x), 4) for x in ar_hits.mean(axis=0).tolist()],
        "ar_mean_accept": round(float(ar_prefix.mean()), 4),
        "shortlist_cov": round(cov_sum / n, 4),
        "n_samples": n,
        "by_category": by_cat,
    }


def _compute_h_raw_for_subset_3layer(
    drafter,
    traces: dict[str, np.ndarray],
    anchor_embeds: np.ndarray,
    indices: np.ndarray,
    params: dict[str, Any],
    *,
    lora_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute `h_raw` and `taps_anchor` for `indices` using current 3-layer params."""
    import mlx.core as mx

    n = int(indices.size)
    h_out = np.empty((n, 7, drafter.hidden_size), dtype=np.float16)
    taps_out = np.empty((n, 4, drafter.hidden_size), dtype=np.float16)
    taps_offsets = traces["taps_offsets"]
    all_taps = traces["all_taps"]
    anchor_prompt_idx = traces["anchor_prompt_idx"]
    anchor_pos = traces["anchor_pos"]

    by_prompt: dict[int, list[tuple[int, int]]] = {}
    for local_i, global_i in enumerate(indices.tolist()):
        by_prompt.setdefault(int(anchor_prompt_idx[global_i]), []).append((local_i, global_i))

    for p_idx, pairs in by_prompt.items():
        t_lo = int(taps_offsets[p_idx])
        t_hi = int(taps_offsets[p_idx + 1])
        taps_p = all_taps[t_lo:t_hi]
        max_pos = max(int(anchor_pos[g]) for _, g in pairs)
        ctx_k, ctx_v = _build_prompt_ctx_kv_functional(
            drafter, mx.array(taps_p[:max_pos]), params["fuse_weight"], kv_dtype=mx.float16
        )
        mx.eval(*ctx_k, *ctx_v)

        batch_local: list[int] = []
        batch_h: list[Any] = []
        for local_i, global_i in pairs:
            pos = int(anchor_pos[global_i])
            taps_out[local_i] = taps_p[pos - 1]
            h_pre = _run_3layers_functional(
                drafter,
                mx.array(anchor_embeds[global_i]),
                ctx_k,
                ctx_v,
                pos,
                params,
                lora_scale=lora_scale,
                kv_dtype=mx.float16,
            ).astype(mx.float16)
            batch_local.append(local_i)
            batch_h.append(h_pre)
            if len(batch_h) >= 16:
                st = mx.stack(batch_h, axis=0)
                mx.eval(st)
                arr = np.asarray(st)
                for k, li in enumerate(batch_local):
                    h_out[li] = arr[k]
                batch_local.clear()
                batch_h.clear()
        if batch_h:
            st = mx.stack(batch_h, axis=0)
            mx.eval(st)
            arr = np.asarray(st)
            for k, li in enumerate(batch_local):
                h_out[li] = arr[k]
        mx.clear_cache()

    return h_out, taps_out


def train_adapter(
    traces_path: str | Path = DEFAULT_TRACES_PATH,
    *,
    drafter=None,
    drafter_path: str | Path | None = None,
    drafter_name: str = "default",
    target=None,
    model_path: str | Path | None = None,
    out_path: str | Path = DEFAULT_ADAPTER_PATH,
    head_only: bool = True,
    lora_rank: int = 0,
    lora_alpha: float = 16.0,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 3e-4,
    min_lr_ratio: float = 0.05,
    anchor_l2: float = 1e-3,
    grad_clip: float = 1.0,
    step_weights: Sequence[float] = DEFAULT_STEP_WEIGHTS,
    scheduled_sampling_max: float = 0.35,
    shortlist_limit: int = DEFAULT_SHORTLIST_LIMIT,
    val_fraction: float = 0.2,
    select_by: str = "loss",
    seed: int = 42,
    hidden_cache_path: str | Path | None = DEFAULT_HIDDEN_CACHE_PATH,
    use_hidden_cache: bool = True,
    grad_accum: int = 4,
    positions_per_step_3layer: int = 16,
    verbose: bool = True,
) -> dict[str, Any]:
    """Distill a lightweight DSpark adapter from collected teacher traces.

    Default (`head_only=True`) precomputes frozen 3-layer pre-norm states once
    and trains the 4.53M-param RNN head + `fuse_weight` + `final_norm` +
    `head_dflare_norm` in ~20-30s on M5 Metal. Pass `head_only=False`
    (`--train-3layers`) to additionally adapt `fuse_weight[0:3]`, `mask_embed`,
    and optional rank-16 LoRA on `o_proj` & `down_proj`.
    """
    _ensure_upstream_on_path()
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    from runtime_mlx.inkling.drafter import DSparkDrafterMLX, resolve_drafter_files

    from .engine import ALLOCATOR_CACHE_BYTES

    if select_by not in ("loss", "accept"):
        raise ValueError(f"select_by must be 'loss' or 'accept', got {select_by!r}")
    step_w = tuple(float(x) for x in step_weights)
    if len(step_w) != 7:
        raise ValueError(f"step_weights must have 7 values, got {len(step_w)}")

    t_start = time.perf_counter()
    mx.set_cache_limit(ALLOCATOR_CACHE_BYTES)
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    traces_file = Path(traces_path).expanduser()
    traces = _load_traces(traces_file)
    n_samples = int(traces["anchor_ids"].size)
    if n_samples == 0:
        raise ValueError(f"no training samples found in {traces_file}")

    categories = [str(c) for c in traces["categories"].tolist()]
    anchor_prompt_idx = traces["anchor_prompt_idx"].astype(np.int32, copy=False)
    anchor_ids_all = traces["anchor_ids"].astype(np.int32, copy=False)
    target_ids_all = traces["target_ids"].astype(np.int32, copy=False)
    sample_categories = [categories[int(p)] for p in anchor_prompt_idx.tolist()]

    train_prompts, val_prompts = _split_prompts_stratified(categories, val_fraction)
    val_prompt_set = set(val_prompts)
    train_idx = np.asarray(
        [i for i in range(n_samples) if int(anchor_prompt_idx[i]) not in val_prompt_set],
        dtype=np.int32,
    )
    val_idx = np.asarray(
        [i for i in range(n_samples) if int(anchor_prompt_idx[i]) in val_prompt_set],
        dtype=np.int32,
    )
    if train_idx.size == 0:
        raise ValueError("empty training split; provide at least 2 prompts")

    # Resolve & load drafter
    resolved_dpath: Path | None = None
    if drafter is None:
        raw_dpath = _resolve_drafter_path(drafter_path or drafter_name)
        w_path, cfg_path = resolve_drafter_files(
            raw_dpath, fallback_config=LOCAL / "weights" / "config.json"
        )
        resolved_dpath = w_path
        drafter = DSparkDrafterMLX(w_path, cfg_path)
    elif drafter_path is not None:
        resolved_dpath = _resolve_drafter_path(drafter_path)

    # Build frozen 16K shortlist LM head & map target vocab IDs -> shortlist indices
    wq_all, sc_eval, bi_eval, order_sub, qbits, cap = _load_shortlist_head(
        drafter, target=target, model_path=model_path, shortlist_limit=shortlist_limit
    )
    # Use BF16 scales/biases during backward to prevent any FP16 gradient underflow.
    sc_train = sc_eval.astype(mx.bfloat16)
    bi_train = bi_eval.astype(mx.bfloat16)
    mx.eval(wq_all, sc_eval, bi_eval, sc_train, bi_train, order_sub)

    order_np = np.asarray(order_sub, dtype=np.int32).reshape(-1)
    vocab_cap = max(int(order_np.max()) + 1, 201024)
    vocab_to_short = np.full((vocab_cap,), -1, dtype=np.int32)
    vocab_to_short[order_np] = np.arange(order_np.size, dtype=np.int32)

    in_range = (target_ids_all >= 0) & (target_ids_all < vocab_cap)
    safe_vocab = np.where(in_range, target_ids_all, 0)
    mapped_short = np.where(in_range, vocab_to_short[safe_vocab], -1)
    target_mask_all = (mapped_short >= 0).astype(np.float32)
    target_short_all = np.maximum(mapped_short, 0).astype(np.int32)

    anchor_embeds = _resolve_anchor_embeds(traces, target=target, model_path=model_path)

    # Initialize trainable parameters in FP32 from exact pretrained drafter weights
    init_fuse_weight = _read_raw_fuse_weight(resolved_dpath, drafter)
    init_mask_embed = drafter.mask_embed.astype(mx.float32)

    params: dict[str, Any] = {
        "rnn_proj_w": _unpack_linear_f32(drafter.rnn_proj_w),
        "rnn_proj_b": drafter.rnn_proj_b.astype(mx.float32),
        "hidden_out_w": _unpack_linear_f32(drafter.hidden_out_w),
        "hidden_out_b": drafter.hidden_out_b.astype(mx.float32),
        "fuse_weight": init_fuse_weight.astype(mx.float32),
        "final_norm": drafter.final_norm.astype(mx.float32),
        "head_dflare_norm": drafter.head_dflare_norm.astype(mx.float32),
    }

    effective_lora_rank = 0 if head_only else int(lora_rank)
    lora_scale = (
        float(lora_alpha) / float(effective_lora_rank) if effective_lora_rank > 0 else 1.0
    )
    if not head_only:
        params["mask_embed"] = mx.array(init_mask_embed)
        if effective_lora_rank > 0:
            for i in range(drafter.num_layers):
                for proj in ("o_proj", "down_proj"):
                    out_d, in_d = _infer_linear_dims(drafter.layers[i][proj])
                    bound = 1.0 / math.sqrt(float(in_d))
                    params[f"layers.{i}.{proj}.lora_a"] = mx.random.uniform(
                        low=-bound,
                        high=bound,
                        shape=(effective_lora_rank, in_d),
                        dtype=mx.float32,
                    )
                    params[f"layers.{i}.{proj}.lora_b"] = mx.zeros(
                        (out_d, effective_lora_rank), dtype=mx.float32
                    )

    orig_params = {k: mx.array(v) for k, v in params.items()}
    mx.eval(*params.values(), *orig_params.values())
    n_trainable = sum(int(v.size) for v in params.values())

    if verbose:
        mode_str = "head-only" if head_only else f"3-layers (lora_r={effective_lora_rank})"
        print(
            f"[train] mode={mode_str} trainable_params={n_trainable / 1e6:.2f}M "
            f"train={train_idx.size} ({len(train_prompts)} prompts) "
            f"val={val_idx.size} ({len(val_prompts)} prompts) "
            f"shortlist={order_np.size} cov={target_mask_all.mean():.3%}",
            flush=True,
        )

    def _is_better(cand: dict[str, Any], best: dict[str, Any]) -> bool:
        if select_by == "accept":
            return (cand["ar_mean_accept"], -cand["val_ce"]) > (
                best["ar_mean_accept"],
                -best["val_ce"],
            )
        return (cand["val_ce"], -cand["ar_mean_accept"]) < (
            best["val_ce"],
            -best["ar_mean_accept"],
        )

    def _fmt_metrics(label: str, m_dict: dict[str, Any]) -> str:
        cats = " ".join(
            f"{k}={v['ar_mean_accept']:.2f}" for k, v in sorted(m_dict["by_category"].items())
        )
        return (
            f"{label}: val_ce={m_dict['val_ce']:.4f} "
            f"ar_accept={m_dict['ar_mean_accept']:.3f} "
            f"s1={m_dict['tf_acc'][0]:.3f} s2={m_dict['ar_acc'][1]:.3f} "
            f"s3={m_dict['ar_acc'][2]:.3f} [{cats}]"
        )

    history: list[dict[str, Any]] = []
    best_epoch = 0

    if head_only:
        cache_p = (
            Path(hidden_cache_path).expanduser()
            if (use_hidden_cache and hidden_cache_path is not None)
            else None
        )
        d_tag = _file_fingerprint(resolved_dpath) if resolved_dpath and resolved_dpath.is_file() else "inmem"
        cache_tag = f"{_file_fingerprint(traces_file)}:{d_tag}:{n_samples}"
        h_raw_all, taps_anchor_all = _precompute_hidden_states(
            drafter, traces, anchor_embeds, cache_path=cache_p, cache_tag=cache_tag, verbose=verbose
        )

        baseline_metrics = _evaluate_head_metrics(
            params,
            val_idx,
            h_raw_all,
            taps_anchor_all,
            anchor_ids_all,
            target_ids_all,
            target_short_all,
            target_mask_all,
            sample_categories,
            markov_w1=drafter.markov_w1,
            wq_all=wq_all,
            sc_eval=sc_eval,
            bi_eval=bi_eval,
            order_sub=order_sub,
            qbits=qbits,
            cap=cap,
            eps=drafter.eps,
            markov_rank=drafter.markov_rank,
            step_weights=step_w,
        )
        best_metrics = baseline_metrics
        best_params = {k: mx.array(v) for k, v in params.items()}
        mx.eval(*best_params.values())
        if verbose:
            print(f"[eval ] {_fmt_metrics('epoch 0 (base)', baseline_metrics)}", flush=True)

        steps_per_epoch = max(1, (int(train_idx.size) + batch_size - 1) // batch_size)
        total_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = min(max(10, total_steps // 10), max(1, total_steps // 2))
        if total_steps > warmup_steps:
            lr_sched = optim.join_schedules(
                [
                    optim.linear_schedule(lr * min_lr_ratio, lr, warmup_steps),
                    optim.cosine_decay(lr, total_steps - warmup_steps, end=lr * min_lr_ratio),
                ],
                [warmup_steps],
            )
        else:
            lr_sched = optim.cosine_decay(lr, total_steps, end=lr * min_lr_ratio)

        optimizer = optim.AdamW(
            learning_rate=lr_sched,
            betas=[0.9, 0.999],
            eps=1e-8,
            weight_decay=0.0,
            bias_correction=True,
        )
        optimizer.init(params)

        def _loss_fn(p, h_b, t_b, a_b, tid_b, ts_b, tm_b, ss_b):
            ce = _head_multistep_loss(
                p,
                h_b,
                t_b,
                a_b,
                tid_b,
                ts_b,
                tm_b,
                markov_w1=drafter.markov_w1,
                wq_all=wq_all,
                sc_head=sc_train,
                bi_head=bi_train,
                order_sub=order_sub,
                qbits=qbits,
                cap=cap,
                eps=drafter.eps,
                markov_rank=drafter.markov_rank,
                step_weights=step_w,
                ss_use_pred=ss_b,
            )
            reg = _anchor_l2_loss(p, orig_params, anchor_l2)
            return ce + reg, ce, reg

        loss_and_grad = mx.value_and_grad(_loss_fn)

        for epoch in range(1, epochs + 1):
            te0 = time.perf_counter()
            perm = rng.permutation(train_idx)
            p_ss = (
                0.0
                if (epoch == 1 or epochs <= 1 or scheduled_sampling_max <= 0.0)
                else scheduled_sampling_max * float(epoch - 1) / float(epochs - 1)
            )
            ep_ce = 0.0
            ep_reg = 0.0
            n_batches = 0

            for start in range(0, int(perm.size), batch_size):
                sub = perm[start : start + batch_size]
                B = int(sub.size)
                h_b = mx.array(h_raw_all[sub])
                t_b = mx.array(taps_anchor_all[sub])
                a_b = mx.array(anchor_ids_all[sub], dtype=mx.int32)
                tid_b = mx.array(target_ids_all[sub], dtype=mx.int32)
                ts_b = mx.array(target_short_all[sub], dtype=mx.int32)
                tm_b = mx.array(target_mask_all[sub], dtype=mx.float32)
                ss_b = mx.array(rng.random((B, 6)) < p_ss) if p_ss > 0.0 else None

                (tot_l, ce_l, reg_l), grads = loss_and_grad(
                    params, h_b, t_b, a_b, tid_b, ts_b, tm_b, ss_b
                )
                if grad_clip > 0.0:
                    grads, _ = optim.clip_grad_norm(grads, grad_clip)
                params = optimizer.apply_gradients(grads, params)
                mx.eval(tot_l, ce_l, reg_l, params, optimizer.state)
                ep_ce += float(ce_l.item())
                ep_reg += float(reg_l.item())
                n_batches += 1

            val_m = _evaluate_head_metrics(
                params,
                val_idx,
                h_raw_all,
                taps_anchor_all,
                anchor_ids_all,
                target_ids_all,
                target_short_all,
                target_mask_all,
                sample_categories,
                markov_w1=drafter.markov_w1,
                wq_all=wq_all,
                sc_eval=sc_eval,
                bi_eval=bi_eval,
                order_sub=order_sub,
                qbits=qbits,
                cap=cap,
                eps=drafter.eps,
                markov_rank=drafter.markov_rank,
                step_weights=step_w,
            )
            dt_ep = time.perf_counter() - te0
            improved = _is_better(val_m, best_metrics)
            if improved:
                best_metrics = val_m
                best_epoch = epoch
                best_params = {k: mx.array(v) for k, v in params.items()}
                mx.eval(*best_params.values())

            rec = {
                "epoch": epoch,
                "train_ce": round(ep_ce / max(n_batches, 1), 5),
                "train_reg": round(ep_reg / max(n_batches, 1), 5),
                "p_ss": round(p_ss, 3),
                "elapsed_s": round(dt_ep, 2),
                "best": improved,
                "val": val_m,
            }
            history.append(rec)
            if verbose:
                star = " *" if improved else ""
                print(
                    f"[ep {epoch:2d}] train_ce={rec['train_ce']:.4f} reg={rec['train_reg']:.4f} "
                    f"p_ss={p_ss:.2f} ({dt_ep:.1f}s) | {_fmt_metrics('val', val_m)}{star}",
                    flush=True,
                )
            mx.clear_cache()

    else:
        # Full 3-layer + RNN head training (differentiates fuse_weight[0:4], mask_embed, LoRA)
        taps_offsets = traces["taps_offsets"]
        all_taps = traces["all_taps"]
        anchor_pos_all = traces["anchor_pos"].astype(np.int32, copy=False)

        val_h_raw, val_taps_anc = _compute_h_raw_for_subset_3layer(
            drafter, traces, anchor_embeds, val_idx, params, lora_scale=lora_scale
        )
        baseline_metrics = _evaluate_head_metrics(
            params,
            np.arange(val_idx.size, dtype=np.int32),
            val_h_raw,
            val_taps_anc,
            anchor_ids_all[val_idx],
            target_ids_all[val_idx],
            target_short_all[val_idx],
            target_mask_all[val_idx],
            [sample_categories[int(i)] for i in val_idx.tolist()],
            markov_w1=drafter.markov_w1,
            wq_all=wq_all,
            sc_eval=sc_eval,
            bi_eval=bi_eval,
            order_sub=order_sub,
            qbits=qbits,
            cap=cap,
            eps=drafter.eps,
            markov_rank=drafter.markov_rank,
            step_weights=step_w,
        )
        best_metrics = baseline_metrics
        best_params = {k: mx.array(v) for k, v in params.items()}
        mx.eval(*best_params.values())
        if verbose:
            print(f"[eval ] {_fmt_metrics('epoch 0 (base)', baseline_metrics)}", flush=True)

        # Build prompt-grouped microbatches of size `positions_per_step_3layer`
        train_by_prompt: dict[int, list[int]] = {}
        for idx in train_idx.tolist():
            train_by_prompt.setdefault(int(anchor_prompt_idx[idx]), []).append(idx)

        n_micro_per_epoch = sum(
            max(1, (len(v) + positions_per_step_3layer - 1) // positions_per_step_3layer)
            for v in train_by_prompt.values()
        )
        eff_accum = max(1, int(grad_accum))
        steps_per_epoch = max(1, (n_micro_per_epoch + eff_accum - 1) // eff_accum)
        total_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = min(max(8, total_steps // 10), max(1, total_steps // 2))
        if total_steps > warmup_steps:
            lr_sched = optim.join_schedules(
                [
                    optim.linear_schedule(lr * min_lr_ratio, lr, warmup_steps),
                    optim.cosine_decay(lr, total_steps - warmup_steps, end=lr * min_lr_ratio),
                ],
                [warmup_steps],
            )
        else:
            lr_sched = optim.cosine_decay(lr, total_steps, end=lr * min_lr_ratio)

        optimizer = optim.AdamW(
            learning_rate=lr_sched,
            betas=[0.9, 0.999],
            eps=1e-8,
            weight_decay=0.0,
            bias_correction=True,
        )
        optimizer.init(params)

        def _loss_3layer(p, taps_prefix_mx, pos_list, emb_b, taps_anc_b, a_b, tid_b, ts_b, tm_b, ss_b):
            ctx_k, ctx_v = _build_prompt_ctx_kv_functional(
                drafter, taps_prefix_mx, p["fuse_weight"], kv_dtype=mx.bfloat16
            )
            h_list = [
                _run_3layers_functional(
                    drafter,
                    emb_b[k],
                    ctx_k,
                    ctx_v,
                    pos_list[k],
                    p,
                    lora_scale=lora_scale,
                    kv_dtype=mx.bfloat16,
                    differentiable_sdpa=True,
                )
                for k in range(len(pos_list))
            ]
            h_raw_b = mx.stack(h_list, axis=0)
            ce = _head_multistep_loss(
                p,
                h_raw_b,
                taps_anc_b,
                a_b,
                tid_b,
                ts_b,
                tm_b,
                markov_w1=drafter.markov_w1,
                wq_all=wq_all,
                sc_head=sc_train,
                bi_head=bi_train,
                order_sub=order_sub,
                qbits=qbits,
                cap=cap,
                eps=drafter.eps,
                markov_rank=drafter.markov_rank,
                step_weights=step_w,
                ss_use_pred=ss_b,
            )
            reg = _anchor_l2_loss(p, orig_params, anchor_l2)
            return ce + reg, ce, reg

        loss_and_grad_3l = mx.value_and_grad(_loss_3layer)

        for epoch in range(1, epochs + 1):
            te0 = time.perf_counter()
            p_ss = (
                0.0
                if (epoch == 1 or epochs <= 1 or scheduled_sampling_max <= 0.0)
                else scheduled_sampling_max * float(epoch - 1) / float(epochs - 1)
            )
            microbatches: list[tuple[int, np.ndarray]] = []
            for p_idx, s_list in train_by_prompt.items():
                arr = rng.permutation(np.asarray(s_list, dtype=np.int32))
                for start in range(0, int(arr.size), positions_per_step_3layer):
                    microbatches.append((p_idx, arr[start : start + positions_per_step_3layer]))
            order_mb = rng.permutation(len(microbatches))

            acc_grads = None
            acc_count = 0
            ep_ce = 0.0
            ep_reg = 0.0
            n_mb = 0

            for mb_pos_i, mb_idx in enumerate(order_mb.tolist()):
                p_idx, sub = microbatches[mb_idx]
                t_lo = int(taps_offsets[p_idx])
                t_hi = int(taps_offsets[p_idx + 1])
                taps_p = all_taps[t_lo:t_hi]
                pos_list = [int(anchor_pos_all[i]) for i in sub.tolist()]
                max_pos = max(pos_list)
                taps_anc_np = np.stack([taps_p[pos - 1] for pos in pos_list], axis=0)

                B = int(sub.size)
                ss_b = mx.array(rng.random((B, 6)) < p_ss) if p_ss > 0.0 else None

                (tot_l, ce_l, reg_l), grads = loss_and_grad_3l(
                    params,
                    mx.array(taps_p[:max_pos]),
                    pos_list,
                    mx.array(anchor_embeds[sub]),
                    mx.array(taps_anc_np),
                    mx.array(anchor_ids_all[sub], dtype=mx.int32),
                    mx.array(target_ids_all[sub], dtype=mx.int32),
                    mx.array(target_short_all[sub], dtype=mx.int32),
                    mx.array(target_mask_all[sub], dtype=mx.float32),
                    ss_b,
                )
                mx.eval(tot_l, ce_l, reg_l, grads)
                ep_ce += float(ce_l.item())
                ep_reg += float(reg_l.item())
                n_mb += 1

                if acc_grads is None:
                    acc_grads = grads
                else:
                    acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                acc_count += 1

                is_last_mb = mb_pos_i == len(order_mb) - 1
                if acc_count >= eff_accum or is_last_mb:
                    inv_n = 1.0 / float(acc_count)
                    mean_grads = tree_map(lambda g: g * inv_n, acc_grads)
                    if grad_clip > 0.0:
                        mean_grads, _ = optim.clip_grad_norm(mean_grads, grad_clip)
                    params = optimizer.apply_gradients(mean_grads, params)
                    mx.eval(params, optimizer.state)
                    acc_grads = None
                    acc_count = 0

            val_h_raw, val_taps_anc = _compute_h_raw_for_subset_3layer(
                drafter, traces, anchor_embeds, val_idx, params, lora_scale=lora_scale
            )
            val_m = _evaluate_head_metrics(
                params,
                np.arange(val_idx.size, dtype=np.int32),
                val_h_raw,
                val_taps_anc,
                anchor_ids_all[val_idx],
                target_ids_all[val_idx],
                target_short_all[val_idx],
                target_mask_all[val_idx],
                [sample_categories[int(i)] for i in val_idx.tolist()],
                markov_w1=drafter.markov_w1,
                wq_all=wq_all,
                sc_eval=sc_eval,
                bi_eval=bi_eval,
                order_sub=order_sub,
                qbits=qbits,
                cap=cap,
                eps=drafter.eps,
                markov_rank=drafter.markov_rank,
                step_weights=step_w,
            )
            dt_ep = time.perf_counter() - te0
            improved = _is_better(val_m, best_metrics)
            if improved:
                best_metrics = val_m
                best_epoch = epoch
                best_params = {k: mx.array(v) for k, v in params.items()}
                mx.eval(*best_params.values())

            rec = {
                "epoch": epoch,
                "train_ce": round(ep_ce / max(n_mb, 1), 5),
                "train_reg": round(ep_reg / max(n_mb, 1), 5),
                "p_ss": round(p_ss, 3),
                "elapsed_s": round(dt_ep, 2),
                "best": improved,
                "val": val_m,
            }
            history.append(rec)
            if verbose:
                star = " *" if improved else ""
                print(
                    f"[ep {epoch:2d}] train_ce={rec['train_ce']:.4f} reg={rec['train_reg']:.4f} "
                    f"p_ss={p_ss:.2f} ({dt_ep:.1f}s) | {_fmt_metrics('val', val_m)}{star}",
                    flush=True,
                )
            mx.clear_cache()

    # Save compact standalone adapter (<15 MB): 2D matrices in FP16, tiny 1D vectors/fuse in FP32
    save_tensors: dict[str, Any] = {
        "rnn_proj_w": best_params["rnn_proj_w"].astype(mx.float16),
        "rnn_proj_b": best_params["rnn_proj_b"].astype(mx.float32),
        "hidden_out_w": best_params["hidden_out_w"].astype(mx.float16),
        "hidden_out_b": best_params["hidden_out_b"].astype(mx.float32),
        "fuse_weight": best_params["fuse_weight"].astype(mx.float32),
        "mask_embed": (
            best_params["mask_embed"] if "mask_embed" in best_params else init_mask_embed
        ).astype(mx.float32),
        "final_norm": best_params["final_norm"].astype(mx.float32),
        "head_dflare_norm": best_params["head_dflare_norm"].astype(mx.float32),
    }
    for k, v in best_params.items():
        if k.startswith("layers."):
            save_tensors[k] = v.astype(mx.float16)

    mx.eval(*save_tensors.values())
    dst = Path(out_path).expanduser()
    dst.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": ADAPTER_FORMAT,
        "mode": "head_only" if head_only else "train_3layers",
        "drafter": resolved_dpath.name if resolved_dpath is not None else drafter_name,
        "lora_rank": str(effective_lora_rank),
        "lora_alpha": str(lora_alpha),
        "lora_scale": f"{lora_scale:.6f}",
        "shortlist_limit": str(shortlist_limit),
        "best_epoch": str(best_epoch),
        "baseline_val_ce": f"{baseline_metrics['val_ce']:.6f}",
        "best_val_ce": f"{best_metrics['val_ce']:.6f}",
        "baseline_ar_accept": f"{baseline_metrics['ar_mean_accept']:.4f}",
        "best_ar_accept": f"{best_metrics['ar_mean_accept']:.4f}",
    }
    mx.save_safetensors(str(dst), save_tensors, metadata=metadata)

    total_s = time.perf_counter() - t_start
    size_mb = dst.stat().st_size / 1e6
    summary = {
        "adapter_path": str(dst),
        "size_mb": round(size_mb, 3),
        "mode": metadata["mode"],
        "trainable_params": n_trainable,
        "lora_rank": effective_lora_rank,
        "best_epoch": best_epoch,
        "elapsed_s": round(total_s, 2),
        "baseline": baseline_metrics,
        "best": best_metrics,
        "delta_val_ce": round(best_metrics["val_ce"] - baseline_metrics["val_ce"], 5),
        "delta_ar_accept": round(
            best_metrics["ar_mean_accept"] - baseline_metrics["ar_mean_accept"], 4
        ),
        "history": history,
    }
    if verbose:
        print(
            f"[done ] saved {dst} ({size_mb:.2f} MB) in {total_s:.1f}s | "
            f"val_ce: {baseline_metrics['val_ce']:.4f} -> {best_metrics['val_ce']:.4f} "
            f"({summary['delta_val_ce']:+.4f}) | "
            f"ar_accept: {baseline_metrics['ar_mean_accept']:.3f} -> "
            f"{best_metrics['ar_mean_accept']:.3f} ({summary['delta_ar_accept']:+.3f})",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# Pure-CPU inspection utility (never initializes Metal / GPU)
# ---------------------------------------------------------------------------


def inspect_artifact(path: str | Path) -> dict[str, Any]:
    """Inspect a saved traces `.npz` or adapter `.safetensors` on CPU without touching GPU."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(p)
    size_mb = round(p.stat().st_size / 1e6, 3)
    if p.suffix == ".safetensors":
        with p.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr.pop("__metadata__", {})
        tensors = {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in sorted(hdr.items())}
        return {"path": str(p), "size_mb": size_mb, "metadata": meta, "tensors": tensors}
    if p.suffix == ".npz":
        with np.load(str(p), allow_pickle=False) as z:
            arrays = {
                k: {"dtype": str(z[k].dtype), "shape": list(z[k].shape)}
                for k in sorted(z.files)
            }
        return {"path": str(p), "size_mb": size_mb, "arrays": arrays}
    raise ValueError(f"unsupported artifact suffix: {p.suffix!r}")


# ---------------------------------------------------------------------------
# CLI entrypoint (`python -m inkbench.drafter_tune ...`)
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MLX multi-step distillation trainer for DSparkDrafterMLX."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Collect exact target traces on TRAIN_PROMPTS.")
    p_col.add_argument("--tokens-per-prompt", type=int, default=256)
    p_col.add_argument("--out", type=Path, default=DEFAULT_TRACES_PATH)
    p_col.add_argument("--drafter", default="default")
    p_col.add_argument("--model", type=Path, default=None)
    p_col.add_argument(
        "--fast-model",
        action="store_true",
        help="Use repacked FastModel from .local/weights_fast (ignored if --model is set).",
    )
    p_col.add_argument("--prefill-chunk", type=int, default=256)
    p_col.add_argument("--serial", action="store_true", help="Disable speculative trace capture.")
    p_col.add_argument("--direct", action="store_true", help="Prefill direct answer header.")
    p_col.add_argument("--max-prompts", type=int, default=None, help="Limit number of prompts.")

    def _add_train_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--traces", type=Path, default=DEFAULT_TRACES_PATH)
        p.add_argument("--out", type=Path, default=DEFAULT_ADAPTER_PATH)
        p.add_argument("--drafter", default="default")
        p.add_argument("--model", type=Path, default=None)
        p.add_argument(
            "--fast-model",
            action="store_true",
            help="Read shortlist head from .local/weights_fast (ignored if --model is set).",
        )
        mode_grp = p.add_mutually_exclusive_group()
        mode_grp.add_argument(
            "--head-only",
            dest="head_only",
            action="store_true",
            default=True,
            help="Precompute frozen 3-layer h_raw once and train RNN head + norms (default).",
        )
        mode_grp.add_argument(
            "--train-3layers",
            dest="head_only",
            action="store_false",
            help="End-to-end 3-layer + RNN head training (mask_embed, fuse_weight[0:4], LoRA).",
        )
        p.add_argument("--lora-rank", type=int, default=None)
        p.add_argument("--lora-alpha", type=float, default=16.0)
        p.add_argument("--epochs", type=int, default=8)
        p.add_argument("--batch-size", type=int, default=64)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--anchor-l2", type=float, default=1e-3)
        p.add_argument("--grad-clip", type=float, default=1.0)
        p.add_argument("--ss-max", type=float, default=0.35)
        p.add_argument("--shortlist-limit", type=int, default=DEFAULT_SHORTLIST_LIMIT)
        p.add_argument("--val-fraction", type=float, default=0.2)
        p.add_argument("--select-by", choices=("loss", "accept"), default="loss")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--hidden-cache", type=Path, default=DEFAULT_HIDDEN_CACHE_PATH)
        p.add_argument("--no-hidden-cache", action="store_true")
        p.add_argument("--grad-accum", type=int, default=4)
        p.add_argument("--positions-per-step", type=int, default=16)

    p_tr = sub.add_parser("train", help="Train standalone DSpark adapter from saved traces.")
    _add_train_args(p_tr)

    p_all = sub.add_parser("all", help="Collect traces and immediately train adapter.")
    p_all.add_argument("--tokens-per-prompt", type=int, default=256)
    p_all.add_argument("--prefill-chunk", type=int, default=256)
    p_all.add_argument("--serial", action="store_true")
    p_all.add_argument("--direct", action="store_true")
    p_all.add_argument("--max-prompts", type=int, default=None)
    _add_train_args(p_all)

    p_ins = sub.add_parser("inspect", help="Inspect a traces .npz or adapter .safetensors.")
    p_ins.add_argument("path", type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "inspect":
        print(json.dumps(inspect_artifact(args.path), indent=2))
        return 0

    model_path = args.model
    if model_path is None and getattr(args, "fast_model", False):
        model_path = LOCAL / "weights_fast"

    if args.command in ("collect", "all"):
        prompts = (
            TRAIN_PROMPTS[: args.max_prompts]
            if args.max_prompts is not None
            else TRAIN_PROMPTS
        )
        cats = (
            TRAIN_CATEGORIES[: args.max_prompts]
            if args.max_prompts is not None
            else TRAIN_CATEGORIES
        )
        traces_out = args.out if args.command == "collect" else args.traces
        col_res = collect_traces(
            prompts=prompts,
            categories=cats,
            tokens_per_prompt=args.tokens_per_prompt,
            out_path=traces_out,
            drafter_name=args.drafter,
            use_speculative=not args.serial,
            prefill_chunk=args.prefill_chunk,
            direct=args.direct,
            model_path=model_path,
        )
        if args.command == "collect":
            print(json.dumps({k: v for k, v in col_res.items() if k != "per_prompt"}, indent=2))
            return 0

    lora_rank = args.lora_rank
    if lora_rank is None:
        lora_rank = 0 if args.head_only else 16
    res = train_adapter(
        args.traces,
        drafter_name=args.drafter,
        model_path=model_path,
        out_path=args.out,
        head_only=args.head_only,
        lora_rank=lora_rank,
        lora_alpha=args.lora_alpha,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        anchor_l2=args.anchor_l2,
        grad_clip=args.grad_clip,
        scheduled_sampling_max=args.ss_max,
        shortlist_limit=args.shortlist_limit,
        val_fraction=args.val_fraction,
        select_by=args.select_by,
        seed=args.seed,
        hidden_cache_path=args.hidden_cache,
        use_hidden_cache=not args.no_hidden_cache,
        grad_accum=args.grad_accum,
        positions_per_step_3layer=args.positions_per_step,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
