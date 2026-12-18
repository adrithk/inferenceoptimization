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
"""

from collections.abc import Iterator, Sequence
import time
from typing import Any

import numpy as np

from . import shortlist

SHORTLIST_LIMIT = 16384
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


def shortlist_subset(drafter, limit: int = SHORTLIST_LIMIT) -> np.ndarray | None:
    """Return the leading `limit` entries of the drafter's ranked shortlist, if present."""
    ids = getattr(drafter, "shortlist_ids", None)
    if ids is None:
        return None
    arr = np.asarray(ids, dtype=np.int32).reshape(-1)
    if limit > 0 and arr.size > limit:
        return np.ascontiguousarray(arr[:limit])
    return np.ascontiguousarray(arr)


def linear_head_prob1(head, shortlist_ids: np.ndarray | None):
    """Compiled B=1 top-1 token + probability scorer over a compact 4-bit shortlist."""
    import mlx.core as mx

    key = head._shortlist_key(5, 4, shortlist_ids)
    cache = getattr(head, "_inkbench_lin1_cache", None)
    if cache is None:
        cache = {}
        head._inkbench_lin1_cache = cache
    if key in cache:
        return cache[key]

    wq_all, sc_all, bi_all, order_sub, qbits = shortlist.build(head, shortlist_ids)
    mx.clear_cache()
    cap = float(head.cap or 0.0)

    @mx.compile
    def _post1(scores: mx.array):
        z = mx.tanh(scores / cap) * cap if cap > 0.0 else scores
        lse = mx.logsumexp(z, axis=-1, keepdims=True)
        idx = mx.argmax(z, axis=-1, keepdims=True).astype(mx.int32)
        tok = order_sub[idx[0, 0]].astype(mx.int32)
        prob = mx.exp(mx.take_along_axis(z, idx, axis=-1)[0, 0] - lse[0, 0])
        return tok, prob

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


def compiled_linear_rollout(drafter, head, shortlist_ids: np.ndarray | None, eff_d: int):
    """Return a cached `@mx.compile` `eff_d`-step B=1 linear rollout function."""
    import mlx.core as mx
    from runtime_mlx.inkling.drafter import _rnn_update_compiled

    key = (id(drafter), head._shortlist_key(5, 4, shortlist_ids), int(eff_d))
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

    @mx.compile
    def _rollout(anc_tok: mx.array, h: mx.array, f_rnn: mx.array):
        state = zero_state
        prev_tok = anc_tok
        toks = [anc_tok[0]]
        probs = []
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
            toks.append(tok)
            probs.append(prob)
            prev_tok = tok.reshape(1)
        return mx.stack(toks, axis=0), mx.stack(probs, axis=0)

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
):
    """Zero-sync B=1 linear chain proposal returning `(block_toks[D+1], step_probs[D])`.

    `block_toks` has `anchor_tok` prepended at index 0 so `block_toks[:best_T]`
    stays entirely on GPU without a host round-trip."""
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
    for s in range(1, eff_d + 1):
        prev_emb = drafter.markov_w1(prev_tok)[0]
        inp = mx.concatenate([state, prev_emb, h[s], drafter.f_rnn], axis=0)[None, :]
        proj = (drafter.rnn_proj_w(inp) + drafter.rnn_proj_b)[0]
        state, latent = _rnn_update_compiled(state, proj)
        delta_h = drafter.hidden_out_w(latent[None, :])[0] + drafter.hidden_out_b
        tok, prob = score1_fn(h[s] + delta_h)
        toks.append(tok)
        probs.append(prob)
        prev_tok = tok.reshape(1)
    return mx.stack(toks, axis=0), mx.stack(probs, axis=0)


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
) -> Iterator[list[int]]:
    """Exact greedy decoding loop tuned for base 8-core Apple M5 Air."""
    import mlx.core as mx
    from runtime_mlx.inkling.generate import _prefill_prompt, _unwrap_model
    from runtime_mlx.inkling_codec import SuffixCopyIndex

    m = _unwrap_model(target)
    eos = {int(x) for x in eos_ids}
    tap_ids = drafter.target_layer_ids
    sl_ids = shortlist_subset(drafter, shortlist_limit)
    score1_fn = linear_head_prob1(m.lm_head, sl_ids)
    rollouts = {
        d: compiled_linear_rollout(drafter, m.lm_head, sl_ids, d)
        for d in (3, 5, 7)
        if d <= drafter.block_size - 1
    }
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
            toks_mx, probs_mx = propose_linear_probs(
                drafter,
                nxt_anchor,
                m.embed,
                score1_fn,
                md,
                trim_blen=trim_blen,
                rollout_fn=rollouts.get(md),
            )
            ev = [toks_mx, probs_mx, drafter.f_rnn]
            ev.extend(x for x in drafter.ctx_k if x is not None)
            ev.extend(x for x in drafter.ctx_v if x is not None)
            mx.async_eval(*ev)
            return ("lin", (toks_mx, probs_mx))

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
                            toks_mx, probs_mx = propose_linear_probs(
                                drafter,
                                anchor,
                                m.embed,
                                score1_fn,
                                md,
                                trim_blen=trim_blen,
                                rollout_fn=rollouts.get(md),
                            )
                            pkind, pdata = "lin", (toks_mx, probs_mx)
                if pkind == "lin":
                    if copy_idx is not None:
                        copy_idx.reset_streak()
                    toks_mx, probs_mx = pdata
                    mx.eval(toks_mx, probs_mx)
                    p_list = probs_mx.tolist()
                    if p_list:
                        ema_p1 = 0.65 * ema_p1 + 0.35 * float(p_list[0])
                    best_T = select_linear_length(
                        p_list,
                        ctx_now,
                        draft_ms=draft_ms,
                        max_T=min(max_T, rem_toks),
                        conf_scale=conf_scale,
                    )
                    if best_T == 1:
                        kind = "serial"
                    else:
                        kind = "linear"
                        draft_list = toks_mx.tolist()[:best_T]
                        draft_gpu = toks_mx[:best_T]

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
                draft_gpu, cache=cache, tap_visits=tap_ids, tree_spec=None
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
                if emitted_total >= max_tokens:
                    break
                chunk.append(tok_id)
                emitted_total += 1
                if tok_id in eos:
                    break
            n_emitted = len(chunk)

            if is_copy_round and copy_idx is not None:
                copy_idx.record_outcome(k_match, block_size)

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
                        kind="copy" if is_copy_round else "linear",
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
