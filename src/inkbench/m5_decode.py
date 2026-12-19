"""Pipelined M5-Air-calibrated exact speculative decoder (`exact-m5`).

Preserves 100% identical greedy output to serial decoding by verifying every
proposed block through the bit-exact local verifier (`inkbench.exact`).
Combines:
  - Compiled B=1, k=1 linear-chain drafting over a 16K frequency shortlist (zero
    branching forest / argpartition overhead, ~2.6–3.4 ms draft vs 5.5 ms upstream)
  - Adaptive draft depth (3 / 5 / 7) without skip-cooldown starvation
  - Base 8-core M5 Air exact-verifier cost table (replacing M5 Max latency ratios)
  - Single-buffer async pipelining of `push_context` + next-round draft before yield
  - Exact n-gram suffix copy (`min_ngram=5`, up to 16 tokens) accelerated by `c8` + `lut8` + `s8l1`
  - Zero-extra-draft F3/F4 micro-forks on the step-1 top-2 token, verified as an
    exact causal tree (`make_tree_spec` + `commit_tree_verify`)
"""

from collections.abc import Iterator, Sequence
import time
from typing import Any

import numpy as np

from . import shortlist

SHORTLIST_LIMIT = 16384
FAST_SHORTLIST_LIMIT = 24576
MIN_NGRAM = 5
COPY_MAX_T = 16
MAX_DRAFT_T = 8
CONF_SCALE = 0.95
DRAFT_MS_EST = 2.2

# Base 8-core M5 Air exact-verifier cost curve (ms, sg8 + c8 + lut8 + s8l1) with
# conservative deep-block risk weighting for autoregressive step-confidence decay.
# Ratios to T=1 are invariant under uniform thermal frequency scaling.
M5_AIR_LINEAR_SHORT: dict[int, float] = {
    1: 45.5,
    2: 61.0,
    3: 74.5,
    4: 86.0,
    5: 102.0,
    6: 114.0,
    7: 126.0,
    8: 138.0,
}
M5_AIR_LINEAR_LONG: dict[int, float] = {
    k: v * 1.03 for k, v in M5_AIR_LINEAR_SHORT.items()
}

# Measured steady-state M5 Air verify cost curve (ms) for 8.90 GB Loop-Aware
# LM2_gs64 + LM3_gs128 `FastModel` (`exact_rows=True`, ctx=64):
#   T=1: 24.41ms (1.000x), T=2: 30.08ms (1.232x), T=3: 34.30ms (1.405x),
#   T=4: 39.07ms (1.601x), T=5: 43.22ms (1.771x), T=6: 48.58ms (1.990x),
#   T=7: 55.04ms (2.255x), T=8: 60.98ms (2.498x).
FAST_M5_LINEAR_SHORT: dict[int, float] = {
    1: 24.41,
    2: 30.08,
    3: 34.30,
    4: 39.07,
    5: 43.22,
    6: 48.58,
    7: 55.04,
    8: 60.98,
}
FAST_M5_LINEAR_LONG: dict[int, float] = {
    k: v * 1.03 for k, v in FAST_M5_LINEAR_SHORT.items()
}

# Micro-fork topologies sharing the drafter's single rollout (no extra draft):
#   F3 = [anc, top1, top2]       F4 (DFS order) = [anc, top1, d2, top2]
F3_PARENTS: tuple[int, ...] = (-1, 0, 0)
F4_PARENTS: tuple[int, ...] = (-1, 0, 1, 0)


def shortlist_subset(drafter, limit: int = SHORTLIST_LIMIT) -> np.ndarray | None:
    """Return the leading `limit` entries of the drafter's ranked shortlist, if present."""
    ids = getattr(drafter, "shortlist_ids", None)
    if ids is None:
        return None
    arr = np.asarray(ids, dtype=np.int32).reshape(-1)
    if limit > 0 and arr.size > limit:
        return np.ascontiguousarray(arr[:limit])
    return np.ascontiguousarray(arr)


def linear_head_prob1(head, shortlist_ids: np.ndarray | None, *, top2: bool = False):
    """Compiled B=1 top-1 token + probability scorer over a compact 4-bit shortlist.

    With `top2=True` it returns `(tok, prob, top2_tok, top2_prob)` by masking the
    argmax and taking a second argmax over the same logits (no extra matmul)."""
    import mlx.core as mx

    key = head._shortlist_key(5, 4, shortlist_ids)
    if top2:
        key = (key, "top2")
    cache = getattr(head, "_inkbench_lin1_cache", None)
    if cache is None:
        cache = {}
        head._inkbench_lin1_cache = cache
    if key in cache:
        return cache[key]

    wq_all, sc_all, bi_all, order_sub, qbits = shortlist.build(head, shortlist_ids)
    mx.clear_cache()
    cap = float(head.cap or 0.0)
    ar_s = mx.arange(int(order_sub.shape[0]), dtype=mx.int32)[None, :]

    @mx.compile
    def _post1(scores: mx.array):
        z = mx.tanh(scores / cap) * cap if cap > 0.0 else scores
        lse = mx.logsumexp(z, axis=-1, keepdims=True)
        idx = mx.argmax(z, axis=-1, keepdims=True).astype(mx.int32)
        tok = order_sub[idx[0, 0]].astype(mx.int32)
        prob = mx.exp(mx.take_along_axis(z, idx, axis=-1)[0, 0] - lse[0, 0])
        if not top2:
            return tok, prob
        return (tok, prob) + _second(z, lse, idx, ar_s, order_sub)

    def score1(h1: mx.array):
        scores = mx.quantized_matmul(
            h1.reshape(1, 2304).astype(mx.float16),
            wq_all,
            sc_all,
            bi_all,
            transpose=True,
            group_size=64,
            bits=qbits,
        ).astype(mx.float32)
        return _post1(scores)

    cache[key] = score1
    return score1


def _second(z, lse, idx, ar_s, order_sub):
    """Step-1 runner-up `(top2_tok, top2_prob)`: mask the argmax, take argmax again."""
    import mlx.core as mx

    z2 = mx.where(ar_s == idx, mx.array(-1e30, dtype=mx.float32), z)
    idx2 = mx.argmax(z2, axis=-1, keepdims=True).astype(mx.int32)
    tok2 = order_sub[idx2[0, 0]].astype(mx.int32)
    prob2 = mx.exp(mx.take_along_axis(z2, idx2, axis=-1)[0, 0] - lse[0, 0])
    return tok2, prob2


def compiled_linear_rollout(
    drafter,
    head,
    shortlist_ids: np.ndarray | None,
    eff_d: int,
    *,
    top2: bool = False,
):
    """Return a cached `@mx.compile` `eff_d`-step B=1 linear rollout function.

    The function returns `(toks[D+1], probs[D])`, or with `top2=True`
    `(toks[D+1], probs[D], top2_tok, top2_prob)` where the step-1 runner-up is
    taken from the already computed step-1 logits (zero extra matmul)."""
    import mlx.core as mx
    from runtime_mlx.inkling.drafter import _rnn_update_compiled

    key = (id(drafter), head._shortlist_key(5, 4, shortlist_ids), int(eff_d))
    if top2:
        key = key + ("top2",)
    cache = getattr(head, "_inkbench_rollout_cache", None)
    if cache is None:
        cache = {}
        head._inkbench_rollout_cache = cache
    if key in cache:
        return cache[key]

    wq_all, sc_all, bi_all, order_sub, qbits = shortlist.build(head, shortlist_ids)
    mx.clear_cache()
    cap = float(head.cap or 0.0)
    zero_state = drafter._zero_state
    rpb = drafter.rnn_proj_b
    hob = drafter.hidden_out_b
    ar_s = mx.arange(int(order_sub.shape[0]), dtype=mx.int32)[None, :]

    @mx.compile
    def _rollout(anc_tok: mx.array, h: mx.array, f_rnn: mx.array):
        state = zero_state
        prev_tok = anc_tok
        toks = [anc_tok[0]]
        probs = []
        second = ()
        for s in range(1, eff_d + 1):
            prev_emb = drafter.markov_w1(prev_tok)[0]
            inp = mx.concatenate([state, prev_emb, h[s], f_rnn], axis=0)[None, :]
            proj = (drafter.rnn_proj_w(inp) + rpb)[0]
            state, latent = _rnn_update_compiled(state, proj)
            delta_h = drafter.hidden_out_w(latent[None, :])[0] + hob
            h1 = (h[s] + delta_h).reshape(1, 2304).astype(mx.float16)
            scores = mx.quantized_matmul(
                h1, wq_all, sc_all, bi_all, transpose=True, group_size=64, bits=qbits
            ).astype(mx.float32)
            z = mx.tanh(scores / cap) * cap if cap > 0.0 else scores
            lse = mx.logsumexp(z, axis=-1, keepdims=True)
            idx = mx.argmax(z, axis=-1, keepdims=True).astype(mx.int32)
            tok = order_sub[idx[0, 0]].astype(mx.int32)
            prob = mx.exp(mx.take_along_axis(z, idx, axis=-1)[0, 0] - lse[0, 0])
            if top2 and s == 1:
                second = _second(z, lse, idx, ar_s, order_sub)
            toks.append(tok)
            probs.append(prob)
            prev_tok = tok.reshape(1)
        return (mx.stack(toks, axis=0), mx.stack(probs, axis=0)) + second

    cache[key] = _rollout
    return _rollout


def propose_linear_probs(
    drafter,
    anchor_tok: int,
    embed_fn,
    score1_fn,
    max_depth: int,
    *,
    trim_blen: bool = True,
    rollout_fn=None,
    score12_fn=None,
):
    """Zero-sync B=1 linear chain proposal returning `(block_toks[D+1], step_probs[D])`.

    `block_toks` has `anchor_tok` prepended at index 0 so `block_toks[:best_T]`
    stays entirely on GPU without a host round-trip. With `score12_fn` (from
    `linear_head_prob1(..., top2=True)`) step 1 also yields its runner-up and
    the result is `(block_toks, step_probs, top2_tok, top2_prob)`; `rollout_fn`
    must then come from `compiled_linear_rollout(..., top2=True)`."""
    import mlx.core as mx
    from runtime_mlx.inkling.drafter import _rnn_update_compiled

    eff_d = max(1, min(int(max_depth), drafter.block_size - 1))
    anc_mx = mx.array([int(anchor_tok)], dtype=mx.int32)
    anc_emb = embed_fn(anc_mx)[0, 0, :]
    h = drafter._run_3layers(anc_emb, n_toks=(eff_d + 1) if trim_blen else None)
    if rollout_fn is not None:
        return rollout_fn(anc_mx, h, drafter.f_rnn)

    state = drafter._zero_state
    prev_tok = anc_mx
    toks = [anc_mx[0]]
    probs = []
    second = ()
    for s in range(1, eff_d + 1):
        prev_emb = drafter.markov_w1(prev_tok)[0]
        inp = mx.concatenate([state, prev_emb, h[s], drafter.f_rnn], axis=0)[None, :]
        proj = (drafter.rnn_proj_w(inp) + drafter.rnn_proj_b)[0]
        state, latent = _rnn_update_compiled(state, proj)
        delta_h = drafter.hidden_out_w(latent[None, :])[0] + drafter.hidden_out_b
        if score12_fn is not None and s == 1:
            tok, prob, *rest = score12_fn(h[s] + delta_h)
            second = tuple(rest)
        else:
            tok, prob = score1_fn(h[s] + delta_h)
        toks.append(tok)
        probs.append(prob)
        prev_tok = tok.reshape(1)
    return (mx.stack(toks, axis=0), mx.stack(probs, axis=0)) + second


def select_linear_length(
    step_probs: Sequence[float],
    ctx_len: int,
    *,
    draft_ms: float = DRAFT_MS_EST,
    max_T: int = MAX_DRAFT_T,
    conf_scale: float = CONF_SCALE,
) -> int:
    """Return optimal linear block length `T` in `[1, max_T]` for M5 Air."""
    w = max(0.0, min(1.0, (float(ctx_len) - 40.0) / 660.0))
    t1 = M5_AIR_LINEAR_SHORT[1] * (1.0 - w) + M5_AIR_LINEAR_LONG[1] * w
    best_T = 1
    best_rate = 1.0 / (draft_ms + t1)
    cum_p = 0.0
    path_p = 1.0
    cap = min(int(max_T), len(step_probs) + 1, 8)
    for T in range(2, cap + 1):
        p = min(1.0, conf_scale * max(float(step_probs[T - 2]), 1e-7))
        path_p *= p
        cum_p += path_p
        vt = M5_AIR_LINEAR_SHORT[T] * (1.0 - w) + M5_AIR_LINEAR_LONG[T] * w
        rate = (1.0 + cum_p) / (draft_ms + vt)
        if rate > best_rate:
            best_rate = rate
            best_T = T
    return best_T


def select_proposal(
    step_probs: Sequence[float],
    top2_prob: float,
    ctx_len: int,
    *,
    enable_fork: bool = True,
    alt_discount: float = 0.85,
    delta_tree: float = 0.25,
    linear_short: dict[int, float] | None = None,
    linear_long: dict[int, float] | None = None,
    step_scales: Sequence[float] | None = None,
    draft_ms: float = DRAFT_MS_EST,
    max_T: int = MAX_DRAFT_T,
    conf_scale: float = CONF_SCALE,
) -> tuple[str, int, tuple[int, ...] | None]:
    """Pick the highest expected-throughput exact proposal among L1..L_cap, F3, F4.

    Returns `(kind, width, parents)`:
      - `("serial", 1, None)` or `("linear", T, None)` for `2 <= T <= cap`
      - `("tree", 3, F3_PARENTS)` for `[anc, top1, top2]`
      - `("tree", 4, F4_PARENTS)` for DFS `[anc, top1, d2, top2]`

    `linear_short` / `linear_long` override the verify cost curve (ms per block
    width, interpolated over context 40..700); a custom `linear_short` without
    `linear_long` applies at every context. With `enable_fork=False` and default
    tables the choice matches `select_linear_length` exactly.
    """
    if linear_short is None:
        short = M5_AIR_LINEAR_SHORT
        long_ = M5_AIR_LINEAR_LONG if linear_long is None else linear_long
    else:
        short = linear_short
        long_ = linear_short if linear_long is None else linear_long
    w = max(0.0, min(1.0, (float(ctx_len) - 40.0) / 660.0))

    def v_ms(T: int) -> float:
        return short[T] * (1.0 - w) + long_[T] * w

    def scale_at(s: int) -> float:
        if not step_scales:
            return float(conf_scale)
        return float(step_scales[min(s, len(step_scales) - 1)])

    best: tuple[str, int, tuple[int, ...] | None] = ("serial", 1, None)
    best_rate = 1.0 / (float(draft_ms) + v_ms(1))
    table_max = 1
    while table_max + 1 in short and table_max + 1 in long_:
        table_max += 1
    cap = min(int(max_T), len(step_probs) + 1, table_max)

    cum_p = 0.0
    path_p = 1.0
    q1 = p_d2 = 0.0
    for T in range(2, cap + 1):
        s = T - 2
        p_s = min(1.0, scale_at(s) * max(float(step_probs[s]), 1e-7))
        if s == 0:
            q1 = p_s
        elif s == 1:
            p_d2 = p_s
        path_p *= p_s
        cum_p += path_p
        rate = (1.0 + cum_p) / (float(draft_ms) + v_ms(T))
        if rate > best_rate:
            best_rate = rate
            best = ("linear", T, None)

    if enable_fork and float(top2_prob) > 0.0:
        q2 = max(0.0, min(1.0 - q1, scale_at(0) * float(alt_discount) * float(top2_prob)))
        if cap >= 3:
            rate = (1.0 + q1 + q2) / (float(draft_ms) + v_ms(3) + float(delta_tree))
            if rate > best_rate:
                best_rate = rate
                best = ("tree", 3, F3_PARENTS)
        if cap >= 4:
            rate = (1.0 + q1 + q1 * p_d2 + q2) / (
                float(draft_ms) + v_ms(4) + float(delta_tree)
            )
            if rate > best_rate:
                best_rate = rate
                best = ("tree", 4, F4_PARENTS)
    return best


def tree_draft(
    parents: tuple[int, ...], draft_all: Sequence[int], top2_tok: int
) -> list[int]:
    """Node tokens of an F3/F4 micro-fork built from one linear rollout."""
    if parents == F3_PARENTS:
        return [int(draft_all[0]), int(draft_all[1]), int(top2_tok)]
    if parents == F4_PARENTS:
        return [int(draft_all[0]), int(draft_all[1]), int(draft_all[2]), int(top2_tok)]
    raise ValueError(f"unsupported tree topology: {parents!r}")


def tree_accept(
    preds: Sequence[int], draft_list: Sequence[int], children: Sequence[Sequence[int]]
) -> tuple[list[int], list[int]]:
    """Greedy-walk a verified tree; return `(accepted_path, emitted_tokens)`.

    `preds[n]` is the target argmax after node `n`. The walk starts at node 0
    and follows the child whose token equals that argmax; the last emitted token
    is the target prediction at the final accepted node, so the output equals
    serial greedy decoding."""
    path = [0]
    cur = 0
    while True:
        want = int(preds[cur])
        nxt = next((ch for ch in children[cur] if int(draft_list[ch]) == want), -1)
        if nxt < 0:
            break
        path.append(nxt)
        cur = nxt
    return path, [int(draft_list[n]) for n in path[1:]] + [int(preds[cur])]


def tree_commit(
    accepted_path: Sequence[int], n_emitted: int
) -> tuple[list[int], list[int] | None]:
    """Return `(commit_path, tap_gather)` after emitting `n_emitted` tokens.

    `commit_path` is the accepted node prefix kept in the KV cache. `tap_gather`
    is `None` when that path is the contiguous prefix `[0..k)` (verifier taps can
    be sliced), otherwise the node indices to gather taps from."""
    commit_path = [int(n) for n in accepted_path[: min(len(accepted_path), n_emitted)]]
    if commit_path == list(range(len(commit_path))):
        return commit_path, None
    return commit_path, commit_path


def draft_depth(ema_p1: float, max_T: int, block_size: int) -> int:
    """Choose shallow drafts on uncertain spans and deeper drafts on predictable spans."""
    if ema_p1 < 0.45:
        return min(3, max_T - 1, block_size - 1)
    if ema_p1 < 0.72:
        return min(5, max_T - 1, block_size - 1)
    return min(7, max_T - 1, block_size - 1)


def stream(
    target,
    drafter,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int,
    eos_ids: set[int] | Sequence[int],
    prefill_chunk: int = 32,
    trace: list[dict[str, Any]] | None = None,
    shortlist_limit: int = SHORTLIST_LIMIT,
    min_ngram: int = MIN_NGRAM,
    copy_max_T: int = COPY_MAX_T,
    max_T: int = MAX_DRAFT_T,
    conf_scale: float = CONF_SCALE,
    draft_ms: float = DRAFT_MS_EST,
    trim_blen: bool = True,
    enable_fork: bool = True,
    alt_discount: float = 0.85,
    delta_tree: float = 0.25,
    linear_short: dict[int, float] | None = None,
    linear_long: dict[int, float] | None = None,
) -> Iterator[list[int]]:
    """Exact greedy decoding loop tuned for base 8-core Apple M5 Air.

    `enable_fork` adds F3/F4 micro-forks on the drafter's step-1 runner-up,
    verified as an exact causal tree. `linear_short` / `linear_long` override the
    verify cost curve used by `select_proposal` (e.g. a FastModel calibration)."""
    import mlx.core as mx
    from runtime_mlx.inkling.generate import _prefill_prompt, _unwrap_model
    from runtime_mlx.inkling_codec import SuffixCopyIndex

    m = _unwrap_model(target)
    eos = {int(x) for x in eos_ids}
    tap_ids = drafter.target_layer_ids
    sl_ids = shortlist_subset(drafter, shortlist_limit)
    score1_fn = linear_head_prob1(m.lm_head, sl_ids)
    score12_fn = linear_head_prob1(m.lm_head, sl_ids, top2=True) if enable_fork else None
    rollouts = {
        d: compiled_linear_rollout(drafter, m.lm_head, sl_ids, d, top2=enable_fork)
        for d in (3, 5, 7)
        if d <= drafter.block_size - 1
    }
    tree_specs: dict[tuple[int, ...], dict] = {}
    if enable_fork:
        from runtime_mlx.inkling import fast_kernels

        tree_specs = {p: fast_kernels.make_tree_spec(p) for p in (F3_PARENTS, F4_PARENTS)}
    copy_idx = SuffixCopyIndex(min_ngram=min_ngram) if min_ngram > 0 else None
    if copy_idx is not None:
        copy_idx.ingest(prompt_ids)

    old_wire = mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    cache = None
    try:
        first_mx, cache, taps, taps_start, _ = _prefill_prompt(
            m,
            prompt_ids,
            ordered=False,
            prefill_chunk=prefill_chunk,
            prompt_cache=None,
            tap_visits=tap_ids,
            drafter=drafter,
        )
        first_mx = first_mx[0, -1]
        mx.eval(first_mx, taps)
        first = int(first_mx.item())
        drafter.push_context(taps, start_pos=taps_start)
        mx.eval(drafter.f_rnn)

        emitted_total = 1
        anchor = first
        if copy_idx is not None:
            copy_idx.ingest([first])

        ema_p1 = 0.65
        pending = None

        def _flush_drafter_ctx():
            ev = [drafter.f_rnn]
            ev.extend(x for x in drafter.ctx_k if x is not None)
            ev.extend(x for x in drafter.ctx_v if x is not None)
            mx.async_eval(*ev)

        def _submit_next_async(nxt_anchor: int, rem: int):
            if rem <= 1 or nxt_anchor in eos:
                _flush_drafter_ctx()
                return None
            if copy_idx is not None and rem >= 6:
                cd = copy_idx.propose(
                    nxt_anchor,
                    min(rem, copy_max_T),
                    enable_wide_16=(copy_max_T >= 16),
                    enable_wide_32=(copy_max_T >= 32),
                )
                if cd is not None:
                    _flush_drafter_ctx()
                    return ("copy", cd[:copy_max_T])
            md = min(draft_depth(ema_p1, max_T, drafter.block_size), rem - 1)
            if md < 1:
                _flush_drafter_ctx()
                return None
            out = propose_linear_probs(
                drafter,
                nxt_anchor,
                m.embed,
                score1_fn,
                md,
                trim_blen=trim_blen,
                rollout_fn=rollouts.get(md),
                score12_fn=score12_fn,
            )
            ev = [*out, drafter.f_rnn]
            ev.extend(x for x in drafter.ctx_k if x is not None)
            ev.extend(x for x in drafter.ctx_v if x is not None)
            mx.async_eval(*ev)
            return ("lin", out)

        if emitted_total < max_tokens and anchor not in eos:
            pending = _submit_next_async(anchor, max_tokens - emitted_total)
        yield [first]

        while emitted_total < max_tokens and anchor not in eos:
            tr0 = time.perf_counter()
            ctx_now = cache.seq_len
            rem_toks = max_tokens - emitted_total
            is_copy_round = False
            kind = "serial"
            p_list: list[float] = []
            draft_list: list[int] = []
            tspec = None

            pkind, pdata = pending if pending is not None else (None, None)
            pending = None

            if pkind == "copy":
                is_copy_round = True
                draft_list = [int(t) for t in pdata]
                draft_gpu = mx.array(np.array(draft_list, dtype=np.int32))
                kind = "linear"
            else:
                if pkind is None:
                    cd = (
                        copy_idx.propose(
                            anchor,
                            min(rem_toks, copy_max_T),
                            enable_wide_16=(copy_max_T >= 16),
                            enable_wide_32=(copy_max_T >= 32),
                        )
                        if (copy_idx is not None and rem_toks >= 6)
                        else None
                    )
                    if cd is not None:
                        is_copy_round = True
                        draft_list = [int(t) for t in cd[:copy_max_T]]
                        draft_gpu = mx.array(np.array(draft_list, dtype=np.int32))
                        kind = "linear"
                    else:
                        if copy_idx is not None:
                            copy_idx.reset_streak()
                        md = min(draft_depth(ema_p1, max_T, drafter.block_size), rem_toks - 1)
                        if md >= 1:
                            pdata = propose_linear_probs(
                                drafter,
                                anchor,
                                m.embed,
                                score1_fn,
                                md,
                                trim_blen=trim_blen,
                                rollout_fn=rollouts.get(md),
                                score12_fn=score12_fn,
                            )
                            pkind = "lin"
                if pkind == "lin":
                    if copy_idx is not None:
                        copy_idx.reset_streak()
                    toks_mx, probs_mx, *second = pdata
                    mx.eval(toks_mx, probs_mx, *second)
                    p_list = probs_mx.tolist()
                    draft_all = toks_mx.tolist()
                    top2_tok, top2_prob = -1, 0.0
                    if second:
                        top2_tok = int(second[0].item())
                        top2_prob = float(second[1].item())
                        if top2_tok == int(draft_all[1]):
                            top2_prob = 0.0
                    if p_list:
                        ema_p1 = 0.65 * ema_p1 + 0.35 * float(p_list[0])
                    sel_kind, best_T, sel_parents = select_proposal(
                        p_list,
                        top2_prob,
                        ctx_now,
                        enable_fork=enable_fork,
                        alt_discount=alt_discount,
                        delta_tree=delta_tree,
                        linear_short=linear_short,
                        linear_long=linear_long,
                        draft_ms=draft_ms,
                        max_T=min(max_T, rem_toks),
                        conf_scale=conf_scale,
                    )
                    if sel_kind == "serial":
                        kind = "serial"
                    elif sel_kind == "linear":
                        kind = "linear"
                        draft_list = draft_all[:best_T]
                        draft_gpu = toks_mx[:best_T]
                    else:
                        kind = "tree"
                        draft_list = tree_draft(sel_parents, draft_all, top2_tok)
                        draft_gpu = mx.array(np.array(draft_list, dtype=np.int32))
                        tspec = tree_specs[sel_parents]

            tv0 = time.perf_counter()
            if kind == "serial":
                nxt_mx, cache, taps_1 = m.forward_argmax(
                    [anchor], cache=cache, tap_visits=tap_ids
                )
                nxt_mx = nxt_mx[0, -1]
                mx.eval(nxt_mx, taps_1)
                nxt = int(nxt_mx.item())
                drafter.push_context(taps_1, start_pos=cache.seq_len - 1)
                emitted_total += 1
                anchor = nxt
                if copy_idx is not None:
                    copy_idx.ingest([nxt])
                pending = _submit_next_async(anchor, max_tokens - emitted_total)
                tend = time.perf_counter()
                if trace is not None:
                    trace.append(
                        dict(
                            ctx=ctx_now,
                            kind="serial",
                            positions=1,
                            proposed=0,
                            accepted=0,
                            committed=1,
                            skip=False,
                            confidence=p_list,
                            total_ms=1000 * (tend - tr0),
                            proposal_ms=1000 * (tv0 - tr0),
                            verify_commit_ms=1000 * (tend - tv0),
                        )
                    )
                yield [nxt]
                continue

            block_size = len(draft_list)
            base_pos = cache.seq_len
            cache.begin_spec_verify()
            ver_preds_mx, cache, ver_taps = m.forward_all_argmax(
                draft_gpu, cache=cache, tap_visits=tap_ids, tree_spec=tspec
            )
            preds_1d = ver_preds_mx[0]
            accepted_path = None
            if tspec is not None:
                mx.eval(preds_1d, ver_taps)
                accepted_path, raw = tree_accept(
                    preds_1d.tolist(), draft_list, tspec["children"]
                )
                k_match = len(accepted_path) - 1
            else:
                exact_match = (draft_gpu[1:] == preds_1d[:-1]).astype(mx.int32)
                km_mx = mx.sum(mx.cumprod(exact_match, axis=0))
                ft_mx = preds_1d[km_mx]
                mx.eval(km_mx, ft_mx, ver_taps)
                k_match = int(km_mx.item())
                raw = draft_list[1 : k_match + 1] + [int(ft_mx.item())]

            chunk: list[int] = []
            for tok_id in raw:
                if emitted_total >= max_tokens:
                    break
                chunk.append(tok_id)
                emitted_total += 1
                if tok_id in eos:
                    break
            n_emitted = len(chunk)

            if is_copy_round and copy_idx is not None:
                copy_idx.record_outcome(k_match, block_size)

            if accepted_path is not None:
                commit_path, gather = tree_commit(accepted_path, n_emitted)
                cache.commit_tree_verify(commit_path, block_size)
                taps_commit = (
                    ver_taps[: len(commit_path)]
                    if gather is None
                    else ver_taps[mx.array(np.array(gather, dtype=np.int32))]
                )
                drafter.push_context(taps_commit, start_pos=base_pos)
            else:
                k_commit = min(k_match + 1, n_emitted)
                cache.commit_spec_verify(k_commit, block_size)
                drafter.push_context(ver_taps[:k_commit], start_pos=base_pos)
            anchor = chunk[-1] if chunk else anchor
            if copy_idx is not None and chunk:
                copy_idx.ingest(chunk)

            pending = _submit_next_async(anchor, max_tokens - emitted_total)
            tend = time.perf_counter()
            if trace is not None:
                trace.append(
                    dict(
                        ctx=ctx_now,
                        kind="copy" if is_copy_round else kind,
                        positions=block_size,
                        proposed=block_size - 1,
                        accepted=k_match,
                        committed=n_emitted,
                        skip=False,
                        confidence=p_list,
                        total_ms=1000 * (tend - tr0),
                        proposal_ms=1000 * (tv0 - tr0),
                        verify_commit_ms=1000 * (tend - tv0),
                    )
                )
            if chunk:
                yield chunk
    finally:
        if cache is not None and hasattr(cache, "close"):
            cache.close()
        mx.set_wired_limit(old_wire)
