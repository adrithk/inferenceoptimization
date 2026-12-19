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
  - B=2 dual-branch rollout (`compiled_dual_rollout`): steps 2..D extend both the
    top-1 chain and the step-1 runner-up chain in one batched head read, enabling
    the full `la-lb` dual-tree catalog (`DUAL_TREE_SHAPES`, widths 3..8)
  - Fixed-shape dynamic SLC shortlist (`DynamicShortlist`): 12,288 frequency
    rows + 512 prompt/online rows in Q4_gs128 with a `valid_n` mask, so the
    compiled rollout never retraces as the tail grows
"""

from collections.abc import Iterator, Sequence
import hashlib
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

# Placeholder FastModel draft cost / confidence scale (calibrated on live GPU).
FAST_M5_DRAFT_MS = 2.8
FAST_CONF_SCALE = CONF_SCALE

# Fixed-shape dynamic SLC shortlist: base frequency rows + prompt/online tail.
DYN_BASE_LIMIT = 12288
DYN_EXTRA_CAP = 512
DYN_SHORTLIST_GS = 128
DYN_SHORTLIST_BITS = 4
_NEG = -1e30
# Token placed between seeded copy sources so no n-gram spans two of them
# (the reserved padding id; never produced by greedy decoding of real text).
SEED_SEPARATOR = 0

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

# Measured nominal M5 Air verify cost curve (ms) for 8.82 GB Loop-Aware
# LM2_gs64 + LM3_gs128 MoE + Q4_gs128 dense + Tiered Q4/Q3/LM2 lm_head
# `FastModel` (`exact_rows=True`, fused LM_HEAD+argmax, zero-copy hist conv):
#   T=1: 23.78ms (1.000x), T=2: 32.55ms (1.369x), T=3: 40.91ms (1.720x),
#   T=4: 46.46ms (1.954x), T=5: 50.63ms (2.129x), T=6: 56.49ms (2.376x),
#   T=7: 61.64ms (2.592x), T=8: 66.78ms (2.808x).
FAST_M5_LINEAR_SHORT: dict[int, float] = {
    1: 23.78,
    2: 32.55,
    3: 40.91,
    4: 46.46,
    5: 50.63,
    6: 56.49,
    7: 61.64,
    8: 66.78,
}
FAST_M5_LINEAR_LONG: dict[int, float] = {
    k: v * 1.03 for k, v in FAST_M5_LINEAR_SHORT.items()
}


class AdaptiveVerifyCost:
    """Online thermal-adaptive verify cost curve & draft-latency estimator.

    Starts from a calibrated nominal verify curve (`base_short`, `base_long`)
    and updates per-width multipliers from observed round wall-clock timings
    (`verify_ms`, `proposal_ms`). Handles fanless M5 Air `nominal -> fair`
    transitions where `T=1` (memory-bound) slows by ~1.25x while `T>=4`
    (compute-bound) slows by ~1.45-1.60x, tightening `effective_max_T()` under
    throttling to avoid wasted deep drafter steps.
    """

    def __init__(
        self,
        base_short: dict[int, float],
        base_long: dict[int, float] | None = None,
        *,
        draft_ms: float = FAST_M5_DRAFT_MS,
        max_T: int = MAX_DRAFT_T,
        fair_max_T: int = 5,
    ):
        self._keys = sorted(base_short)
        self.base_short = {k: float(base_short[k]) for k in self._keys}
        self.base_long = (
            {k: float(base_long[k]) for k in self._keys}
            if base_long is not None
            else {k: float(base_short[k]) * 1.03 for k in self._keys}
        )
        self.scales = {k: 1.0 for k in self._keys}
        self.short = dict(self.base_short)
        self.long = dict(self.base_long)
        self.draft_ms = float(draft_ms)
        self._max_T = int(max_T)
        self._fair_max_T = min(int(fair_max_T), int(max_T))
        self._rounds = 0

    def effective_max_T(self) -> int:
        high_scale = self.scales.get(4, self.scales.get(3, 1.0))
        if self._rounds >= 3 and high_scale > 1.18:
            return self._fair_max_T
        return self._max_T

    def observe(
        self, width: int, ctx_len: int, verify_ms: float, proposal_ms: float = 0.0
    ) -> None:
        if width not in self.base_short or verify_ms <= 0.0:
            return
        self._rounds += 1
        w = max(0.0, min(1.0, (float(ctx_len) - 40.0) / 660.0))
        exp_ms = self.base_short[width] * (1.0 - w) + self.base_long[width] * w
        if exp_ms <= 0.0:
            return
        r = max(0.75, min(2.20, float(verify_ms) / exp_ms))
        for k in self._keys:
            alpha = 0.30 if k == width else 0.16 / (1.0 + 0.5 * abs(k - width))
            self.scales[k] += alpha * (r - self.scales[k])
        prev_s = 0.0
        for k in self._keys:
            s_val = self.base_short[k] * self.scales[k]
            if k > self._keys[0]:
                s_val = max(s_val, prev_s + 5.0)
            self.short[k] = s_val
            self.long[k] = s_val * (self.base_long[k] / self.base_short[k])
            prev_s = s_val
        if proposal_ms > 0.25:
            p_clamped = max(1.0, min(12.0, float(proposal_ms)))
            self.draft_ms = 0.75 * self.draft_ms + 0.25 * p_clamped

# Micro-fork topologies sharing the drafter's single rollout (no extra draft):
#   F3 = [anc, top1, top2]       F4 (DFS order) = [anc, top1, d2, top2]
F3_PARENTS: tuple[int, ...] = (-1, 0, 0)
F4_PARENTS: tuple[int, ...] = (-1, 0, 1, 0)

# Dual-branch `(la, lb)` trees from one B=2 rollout (widths 1 + la + lb = 3..8).
DUAL_TREE_SHAPES: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 1),
    (3, 1),
    (2, 2),
    (4, 1),
    (3, 2),
    (4, 2),
    (3, 3),
    (5, 2),
    (4, 3),
)


def dual_tree_parents(la: int, lb: int) -> tuple[int, ...]:
    """DFS parents for `[anc, a1..a_la, b1..b_lb]` (branch B hangs off the anchor)."""
    la, lb = int(la), int(lb)
    if la < 1 or lb < 1:
        raise ValueError(f"dual tree needs la >= 1 and lb >= 1, got {(la, lb)}")
    parents = [-1]
    parents.extend(i - 1 for i in range(1, la + 1))
    parents.append(0)
    parents.extend(la + j - 1 for j in range(2, lb + 1))
    return tuple(parents)


def dual_tree_draft(
    la: int, lb: int, a_toks: Sequence[int], b_toks: Sequence[int]
) -> list[int]:
    """Node tokens matching `dual_tree_parents(la, lb)`.

    `a_toks` is `[anc, a1, ..., a_D]` and `b_toks` is `[b1, ..., b_D]`."""
    la, lb = int(la), int(lb)
    if la < 1 or lb < 1 or la + 1 > len(a_toks) or lb > len(b_toks):
        raise ValueError(f"dual tree {(la, lb)} exceeds rollout lengths")
    return [
        int(a_toks[0]),
        *(int(a_toks[1 + i]) for i in range(la)),
        *(int(b_toks[j]) for j in range(lb)),
    ]


def _xp(arr):
    """Array namespace (`numpy` for host mocks, otherwise `mlx.core`)."""
    if isinstance(arr, np.ndarray):
        return np
    import mlx.core as mx

    return mx


def _materialize(*arrs) -> None:
    if arrs and _xp(arrs[0]) is not np:
        import mlx.core as mx

        mx.eval(*arrs)


def _extract_rows(head, ids: np.ndarray, bits: int, gs: int):
    """Return `(wq, sc, bi, order)` for exactly `len(ids)` rows (duplicates kept)."""
    ids = np.ascontiguousarray(np.asarray(ids, dtype=np.int32).reshape(-1))
    if hasattr(head, "extract_shortlist_rows"):
        wq, sc, bi, sel = head.extract_shortlist_rows(ids, bits=int(bits), gs=int(gs))[:4]
    else:
        import mlx.core as mx

        sel = mx.array(ids, dtype=mx.int32)
        if int(bits) == int(head.bits) and int(gs) == int(head.gs):
            wq, sc, bi = head.wq[sel], head.sc[sel], head.bi[sel]
        else:
            deq = mx.dequantize(
                head.wq[sel], head.sc[sel], head.bi[sel], group_size=head.gs, bits=head.bits
            ).astype(mx.float16)
            wq, sc, bi = mx.quantize(deq, group_size=int(gs), bits=int(bits))
    if int(wq.shape[0]) != ids.size or int(sel.shape[0]) != ids.size:
        raise ValueError(
            f"shortlist extraction returned {int(wq.shape[0])} rows for {ids.size} ids"
        )
    xp = _xp(wq)
    order = xp.array(np.asarray(sel).astype(np.int32)) if xp is np else sel.astype(xp.int32)
    return wq, sc, bi, order


class DynamicShortlist:
    """Fixed-shape `base_limit + dyn_cap` row shortlist that stays SLC resident.

    Rows `[0, len(base_ids))` hold the frequency-ranked base slab (cached once
    per head); the `dyn_cap` tail holds novel prompt / generated tokens, padded
    with `base_ids[0]`. `valid_n` marks the live prefix so pad rows never enter
    the softmax, argmax or runner-up."""

    def __init__(
        self,
        head,
        base_ids: np.ndarray,
        *,
        base_limit: int = DYN_BASE_LIMIT,
        dyn_cap: int = DYN_EXTRA_CAP,
        bits: int = DYN_SHORTLIST_BITS,
        gs: int = DYN_SHORTLIST_GS,
    ):
        self.head = head
        self.vocab_size = int(head.vocab_size)
        raw = np.asarray(base_ids, dtype=np.int64).reshape(-1)
        raw = raw[(raw >= 0) & (raw < self.vocab_size)]
        uniq = list(dict.fromkeys(int(t) for t in raw))[: max(1, int(base_limit))]
        if not uniq:
            raise ValueError("DynamicShortlist needs at least one valid base id")
        self.base_ids = np.asarray(uniq, dtype=np.int32)
        self.base_set = frozenset(uniq)
        self.dyn_cap = max(1, int(dyn_cap))
        self.n_rows = int(self.base_ids.size) + self.dyn_cap
        self.bits = int(bits)
        self.gs = int(gs)
        self._pad = int(self.base_ids[0])

        digest = hashlib.blake2b(self.base_ids.tobytes(), digest_size=8).hexdigest()
        key = (digest, self.bits, self.gs)
        cache = getattr(head, "_inkbench_dyn_base_cache", None)
        if cache is None:
            cache = {}
            head._inkbench_dyn_base_cache = cache
        if key not in cache:
            slab = _extract_rows(head, self.base_ids, self.bits, self.gs)
            _materialize(*slab)
            cache[key] = slab
        self._base = cache[key]
        self.dyn_list: list[int] = []
        self._pending: list[int] = []
        self.known: set[int] = set(self.base_set)
        self._tail = None
        self._tensors = None
        self._split = None
        self.valid_n = int(self.base_ids.size)
        self._rebuild_tail()

    def _add(self, tokens: Sequence[int]) -> bool:
        added = False
        for t in tokens:
            if len(self.dyn_list) >= self.dyn_cap:
                break
            t = int(t)
            if 0 <= t < self.vocab_size and t not in self.known:
                self.known.add(t)
                self.dyn_list.append(t)
                added = True
        return added

    def _rebuild_tail(self) -> None:
        ids = self.dyn_list + [self._pad] * (self.dyn_cap - len(self.dyn_list))
        self._tail = _extract_rows(self.head, np.asarray(ids, dtype=np.int32), self.bits, self.gs)
        self.valid_n = int(self.base_ids.size) + len(self.dyn_list)
        self._tensors = None
        self._split = None

    def reset(self, prompt_ids: Sequence[int]) -> None:
        """Start a new prompt: tail = novel prompt tokens (first `dyn_cap`)."""
        self.dyn_list = []
        self._pending = []
        self.known = set(self.base_set)
        self._add(prompt_ids)
        self._rebuild_tail()

    def ingest(self, tokens: Sequence[int], *, min_batch: int = 1) -> bool:
        """Add novel in-range tokens; rebuild tail once `min_batch` novel tokens accumulate."""
        if len(self.dyn_list) + len(self._pending) >= self.dyn_cap:
            return False
        added = False
        for t in tokens:
            if len(self.dyn_list) + len(self._pending) >= self.dyn_cap:
                break
            t = int(t)
            if 0 <= t < self.vocab_size and t not in self.known:
                self.known.add(t)
                self._pending.append(t)
                added = True
        if not added:
            return False
        if len(self._pending) >= max(1, int(min_batch)) or (
            len(self.dyn_list) + len(self._pending) >= self.dyn_cap
        ):
            self.dyn_list.extend(self._pending)
            self._pending.clear()
            self._rebuild_tail()
            return True
        return False

    @property
    def tensors(self):
        """`(wq, sc, bi, order, valid_n)` with constant leading dim `n_rows`."""
        if self._tensors is None:
            xp = _xp(self._base[0])
            parts = tuple(
                xp.concatenate([b, t], axis=0) for b, t in zip(self._base, self._tail)
            )
            _materialize(*parts)
            self._tensors = parts + (xp.array([self.valid_n], dtype=xp.int32),)
        return self._tensors

    @property
    def split_tensors(self):
        """Zero-copy split `(wq_b, sc_b, bi_b, wq_t, sc_t, bi_t, order, valid_n)` (no 15 MB concat)."""
        if self._split is None:
            xp = _xp(self._base[0])
            ord_all = xp.concatenate([self._base[3], self._tail[3]], axis=0)
            self._split = (
                self._base[0],
                self._base[1],
                self._base[2],
                self._tail[0],
                self._tail[1],
                self._tail[2],
                ord_all,
                xp.array([self.valid_n], dtype=xp.int32),
            )
        return self._split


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


def compiled_dual_rollout(
    drafter,
    head,
    eff_d: int,
    *,
    n_rows: int,
    bits: int = DYN_SHORTLIST_BITS,
    gs: int = DYN_SHORTLIST_GS,
    split_tail: bool = False,
):
    """Return a cached `@mx.compile` B=1 -> B=2 dual-branch rollout.

    `fn(anc_tok, h, f_rnn, ...)` takes the shortlist as explicit fixed-shape
    arguments (`n_rows` rows; rows `>= valid_n` are masked), so a dynamic
    shortlist tail never forces a retrace. With `split_tail=True` the immutable
    base slab and compact dynamic tail are passed separately so `ingest()`
    never copies the 15 MB base slab. Step 1 runs B=1 and yields the top-1 `a1`
    plus masked runner-up `b1`; steps `2..eff_d` extend `[a_chain, b_chain]` as
    one B=2 batch sharing a single head read.

    Returns `(a_toks[eff_d + 1], a_probs[eff_d], b_toks[eff_d], b_probs[eff_d])`
    where `a_toks[0]` is the anchor."""
    import mlx.core as mx
    from runtime_mlx.inkling.drafter import _rnn_update_compiled

    eff_d = int(eff_d)
    n_rows = int(n_rows)
    bits = int(bits)
    gs = int(gs)
    split_tail = bool(split_tail)
    adapter = getattr(drafter, "_inkbench_adapter_path", None)
    key = (id(drafter), eff_d, n_rows, bits, gs, split_tail, adapter)
    cache = getattr(head, "_inkbench_dual_rollout_cache", None)
    if cache is None:
        cache = {}
        head._inkbench_dual_rollout_cache = cache
    if key in cache:
        return cache[key]

    cap = float(head.cap or 0.0)
    zero_state = drafter._zero_state
    rpb = drafter.rnn_proj_b
    hob = drafter.hidden_out_b
    ar_s = mx.arange(n_rows, dtype=mx.int32)[None, :]
    neg = mx.array(_NEG, dtype=mx.float32)

    def _run_body(anc_tok, h, f_rnn, logits_fn, order_sub):
        # Step 1 (B=1): top-1 and masked runner-up from the same logits.
        prev_emb = drafter.markov_w1(anc_tok)[0]
        inp = mx.concatenate([zero_state, prev_emb, h[1], f_rnn], axis=0)[None, :]
        proj = (drafter.rnn_proj_w(inp) + rpb)[0]
        st1, latent = _rnn_update_compiled(zero_state, proj)
        delta_h = drafter.hidden_out_w(latent[None, :])[0] + hob
        z = logits_fn((h[1] + delta_h).reshape(1, -1))
        lse = mx.logsumexp(z, axis=-1, keepdims=True)
        idx1 = mx.argmax(z, axis=-1, keepdims=True).astype(mx.int32)
        a1 = order_sub[idx1[0, 0]].astype(mx.int32)
        pa1 = mx.exp(mx.take_along_axis(z, idx1, axis=-1)[0, 0] - lse[0, 0])
        z2 = mx.where(ar_s == idx1, neg, z)
        idx2 = mx.argmax(z2, axis=-1, keepdims=True).astype(mx.int32)
        b1 = order_sub[idx2[0, 0]].astype(mx.int32)
        pb1 = mx.exp(mx.take_along_axis(z2, idx2, axis=-1)[0, 0] - lse[0, 0])

        a_toks = [anc_tok[0], a1]
        a_probs = [pa1]
        b_toks = [b1]
        b_probs = [pb1]
        if eff_d >= 2:
            state2 = mx.stack([st1, st1], axis=0)
            prev2 = mx.stack([a1, b1], axis=0)
            f_b = mx.broadcast_to(f_rnn[None, :], (2, f_rnn.shape[0]))
            for s in range(2, eff_d + 1):
                emb2 = drafter.markov_w1(prev2)
                h_b = mx.broadcast_to(h[s][None, :], (2, h.shape[-1]))
                inp2 = mx.concatenate([state2, emb2, h_b, f_b], axis=-1)
                proj2 = drafter.rnn_proj_w(inp2) + rpb[None, :]
                state2, latent2 = _rnn_update_compiled(state2, proj2)
                delta2 = drafter.hidden_out_w(latent2) + hob[None, :]
                z = logits_fn(h_b + delta2)
                lse = mx.logsumexp(z, axis=-1, keepdims=True)
                idx = mx.argmax(z, axis=-1, keepdims=True).astype(mx.int32)
                toks = order_sub[idx[:, 0]].astype(mx.int32)
                probs = mx.exp(mx.take_along_axis(z, idx, axis=-1)[:, 0] - lse[:, 0])
                a_toks.append(toks[0])
                b_toks.append(toks[1])
                a_probs.append(probs[0])
                b_probs.append(probs[1])
                prev2 = toks
        return (
            mx.stack(a_toks, axis=0),
            mx.stack(a_probs, axis=0),
            mx.stack(b_toks, axis=0),
            mx.stack(b_probs, axis=0),
        )

    if split_tail:
        @mx.compile
        def _roll2_split(anc_tok, h, f_rnn, wq_b, sc_b, bi_b, wq_t, sc_t, bi_t, order_sub, valid_n):
            live = ar_s < valid_n

            def logits(hv):
                hv16 = hv.astype(mx.float16)
                sb = mx.quantized_matmul(hv16, wq_b, sc_b, bi_b, transpose=True, group_size=gs, bits=bits)
                st = mx.quantized_matmul(hv16, wq_t, sc_t, bi_t, transpose=True, group_size=gs, bits=bits)
                scores = mx.concatenate([sb, st], axis=-1).astype(mx.float32)
                z = mx.tanh(scores / cap) * cap if cap > 0.0 else scores
                return mx.where(live, z, neg)

            return _run_body(anc_tok, h, f_rnn, logits, order_sub)

        cache[key] = _roll2_split
        return _roll2_split

    @mx.compile
    def _roll2(anc_tok, h, f_rnn, wq, sc, bi, order_sub, valid_n):
        live = ar_s < valid_n

        def logits(hv):
            scores = mx.quantized_matmul(
                hv.astype(mx.float16), wq, sc, bi, transpose=True, group_size=gs, bits=bits
            ).astype(mx.float32)
            z = mx.tanh(scores / cap) * cap if cap > 0.0 else scores
            return mx.where(live, z, neg)

        return _run_body(anc_tok, h, f_rnn, logits, order_sub)

    cache[key] = _roll2
    return _roll2


def propose_dual_probs(
    drafter,
    anchor_tok: int,
    embed_fn,
    rollout_fn,
    max_depth: int,
    tensors,
    *,
    trim_blen: bool = True,
):
    """Run a `compiled_dual_rollout` function (zero host sync)."""
    import mlx.core as mx

    eff_d = max(1, min(int(max_depth), drafter.block_size - 1))
    anc_mx = mx.array([int(anchor_tok)], dtype=mx.int32)
    anc_emb = embed_fn(anc_mx)[0, 0, :]
    h = drafter._run_3layers(anc_emb, n_toks=(eff_d + 1) if trim_blen else None)
    return rollout_fn(anc_mx, h, drafter.f_rnn, *tensors)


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
    b_probs: Sequence[float] | None = None,
) -> tuple[str, int, tuple[int, ...] | None]:
    """Pick the highest expected-throughput exact proposal among L1..L_cap, F3, F4.

    With `b_probs` (the runner-up chain probabilities from
    `compiled_dual_rollout`: `b_probs[0]` is the step-1 runner-up, later entries
    are conditional continuation probabilities) every `(la, lb)` in
    `DUAL_TREE_SHAPES` is scored instead of only F3/F4; `top2_prob` is then
    ignored for trees. Dual trees are bounded by `max_T` / the cost table, not
    by `len(step_probs) + 1`.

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

    if (
        b_probs is not None
        and enable_fork
        and len(b_probs) >= 1
        and float(b_probs[0]) > 0.0
        and len(step_probs) >= 1
    ):
        q1 = min(1.0, scale_at(0) * max(float(step_probs[0]), 1e-7))
        q2 = max(0.0, min(1.0 - q1, scale_at(0) * float(alt_discount) * float(b_probs[0])))
        tree_cap = min(int(max_T), table_max)
        ea = [0.0]
        path_p = 1.0
        for la in range(1, min(tree_cap - 1, len(step_probs)) + 1):
            path_p *= min(1.0, scale_at(la - 1) * max(float(step_probs[la - 1]), 1e-7))
            ea.append(ea[-1] + path_p)
        eb = [0.0, 1.0]
        path_b = 1.0
        for lb in range(2, min(tree_cap - 1, len(b_probs)) + 1):
            path_b *= min(1.0, scale_at(lb - 1) * max(float(b_probs[lb - 1]), 1e-7))
            eb.append(eb[-1] + path_b)
        for la, lb in DUAL_TREE_SHAPES:
            width = 1 + la + lb
            if width > tree_cap or la >= len(ea) or lb >= len(eb):
                continue
            rate = (1.0 + ea[la] + q2 * eb[lb]) / (
                float(draft_ms) + v_ms(width) + float(delta_tree)
            )
            if rate > best_rate:
                best_rate = rate
                best = ("tree", width, dual_tree_parents(la, lb))
        return best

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


def draft_depth(ema_p1: float, max_T: int, block_size: int, *, allow_d2: bool = False) -> int:
    """Choose shallow drafts on uncertain spans and deeper drafts on predictable spans.

    `allow_d2` adds a depth-2 tier for very uncertain spans (dual-tree rollouts
    still yield F3/F4/2-2 trees at d=2)."""
    if allow_d2:
        if ema_p1 < 0.35:
            d = 2
        elif ema_p1 < 0.52:
            d = 3
        elif ema_p1 < 0.72:
            d = 5
        else:
            d = 7
        return min(d, max_T - 1, block_size - 1)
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
    enable_dual_tree: bool = True,
    dynamic_shortlist: bool = False,
    allow_d2: bool = False,
    adaptive_curve: bool = False,
    prompt_cache=None,
    extra_copy_tokens: Sequence[Sequence[int]] | None = None,
) -> Iterator[list[int]]:
    """Exact greedy decoding loop tuned for base 8-core Apple M5 Air.

    `enable_fork` adds F3/F4 micro-forks on the drafter's step-1 runner-up,
    verified as an exact causal tree. `linear_short` / `linear_long` override the
    verify cost curve used by `select_proposal` (e.g. a FastModel calibration).

    `enable_dual_tree` (with `enable_fork`) drafts with the B=2
    `compiled_dual_rollout` and scores every `DUAL_TREE_SHAPES` tree.
    `dynamic_shortlist` (heads exposing `extract_shortlist_rows`) replaces the
    static shortlist with a fixed-shape `DynamicShortlist` that absorbs prompt
    and generated tokens. `allow_d2` enables the depth-2 draft tier.

    `prompt_cache` (an `inkbench.prefix_cache.PrefixSession`, or the pinned
    runtime's `PromptCache`) reuses prefilled state from earlier turns; a
    session with `offer_live` also receives the final cache. `None` (every
    benchmark) keeps the fresh-cache path unchanged. `extra_copy_tokens` seeds
    the exact suffix-copy index with other token sequences (e.g. workspace
    files) before the prompt; copies are verified like any draft."""
    import mlx.core as mx
    from runtime_mlx.inkling.generate import _prefill_prompt, _unwrap_model
    from runtime_mlx.inkling_codec import SuffixCopyIndex

    m = _unwrap_model(target)
    eos = {int(x) for x in eos_ids}
    tap_ids = drafter.target_layer_ids
    head = m.lm_head

    dyn_sl: DynamicShortlist | None = None
    if dynamic_shortlist and hasattr(head, "extract_shortlist_rows"):
        base_ids = shortlist_subset(drafter, DYN_BASE_LIMIT)
        if base_ids is None:
            base_ids = getattr(head, "_bucket_order_np", None)
        if base_ids is not None:
            head_gs = int(getattr(head, "gs", DYN_SHORTLIST_GS))
            sl_gs = head_gs if (int(getattr(head, "bits", 4)) == 4 and head_gs in (64, 128)) else DYN_SHORTLIST_GS
            dyn_sl = DynamicShortlist(
                head, np.asarray(base_ids)[:DYN_BASE_LIMIT],
                base_limit=DYN_BASE_LIMIT, dyn_cap=DYN_EXTRA_CAP, gs=sl_gs,
            )
            dyn_sl.reset(prompt_ids)
    use_dual = dyn_sl is not None or (enable_fork and enable_dual_tree)
    depth_set = (2, 3, 4, 5, 7) if allow_d2 else (3, 5, 7)
    cost_model = (
        AdaptiveVerifyCost(
            linear_short if linear_short is not None else M5_AIR_LINEAR_SHORT,
            linear_long if linear_long is not None else (M5_AIR_LINEAR_LONG if linear_short is None else None),
            draft_ms=draft_ms,
            max_T=max_T,
        )
        if adaptive_curve
        else None
    )

    score1_fn = score12_fn = None
    rollouts: dict[int, Any] = {}
    static_tensors = None
    dual_cfg: tuple[int, int, int] = (0, 0, 0)
    if dyn_sl is not None:
        dual_cfg = (dyn_sl.n_rows, dyn_sl.bits, dyn_sl.gs)
    elif use_dual:
        sl_ids = shortlist_subset(drafter, shortlist_limit)
        wq_all, sc_all, bi_all, order_sub, qbits = shortlist.build(head, sl_ids)
        n_static = int(order_sub.shape[0])
        static_tensors = (
            wq_all, sc_all, bi_all, order_sub, mx.array([n_static], dtype=mx.int32)
        )
        dual_cfg = (n_static, int(qbits), 64)
    else:
        sl_ids = shortlist_subset(drafter, shortlist_limit)
        score1_fn = linear_head_prob1(head, sl_ids)
        score12_fn = linear_head_prob1(head, sl_ids, top2=True) if enable_fork else None
        rollouts = {
            d: compiled_linear_rollout(drafter, head, sl_ids, d, top2=enable_fork)
            for d in (3, 5, 7)
            if d <= drafter.block_size - 1
        }

    def _dual_fn(d: int):
        n_rows, bits_, gs_ = dual_cfg
        return compiled_dual_rollout(
            drafter, head, d, n_rows=n_rows, bits=bits_, gs=gs_, split_tail=False
        )

    dual_rollouts: dict[int, Any] = (
        {d: _dual_fn(d) for d in depth_set if d <= drafter.block_size - 1} if use_dual else {}
    )

    def _dual_tensors():
        return dyn_sl.tensors if dyn_sl is not None else static_tensors

    def _propose(anchor_tok: int, md: int):
        if use_dual:
            eff_d = max(1, min(int(md), drafter.block_size - 1))
            fn = dual_rollouts.get(eff_d)
            if fn is None:
                fn = dual_rollouts[eff_d] = _dual_fn(eff_d)
            out = propose_dual_probs(
                drafter, anchor_tok, m.embed, fn, eff_d, _dual_tensors(), trim_blen=trim_blen
            )
            return "dual", out
        out = propose_linear_probs(
            drafter,
            anchor_tok,
            m.embed,
            score1_fn,
            md,
            trim_blen=trim_blen,
            rollout_fn=rollouts.get(md),
            score12_fn=score12_fn,
        )
        return "lin", out

    tree_specs: dict[tuple[int, ...], dict] = {}
    tree_shapes: dict[tuple[int, ...], tuple[int, int]] = {}
    if enable_fork:
        from runtime_mlx.inkling import fast_kernels

        tree_specs = {p: fast_kernels.make_tree_spec(p) for p in (F3_PARENTS, F4_PARENTS)}
        if use_dual:
            for la, lb in DUAL_TREE_SHAPES:
                p = dual_tree_parents(la, lb)
                tree_shapes[p] = (la, lb)
                if p not in tree_specs:
                    tree_specs[p] = fast_kernels.make_tree_spec(p)
    copy_idx = SuffixCopyIndex(min_ngram=min_ngram) if min_ngram > 0 else None
    if copy_idx is not None:
        for seq in extra_copy_tokens or ():
            if len(seq) >= min_ngram + 1:
                copy_idx.ingest(seq)
                copy_idx.ingest([SEED_SEPARATOR] * min_ngram)
        copy_idx.ingest(prompt_ids)

    old_wire = mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    cache = None
    emitted_ids: list[int] = []
    try:
        first_mx, cache, taps, taps_start, _ = _prefill_prompt(
            m,
            prompt_ids,
            ordered=False,
            prefill_chunk=prefill_chunk,
            prompt_cache=prompt_cache,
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
        if dyn_sl is not None:
            dyn_sl.ingest([first], min_batch=16)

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
            eff_max_T = cost_model.effective_max_T() if cost_model is not None else max_T
            md = min(
                draft_depth(ema_p1, eff_max_T, drafter.block_size, allow_d2=allow_d2), rem - 1
            )
            if md < 1:
                _flush_drafter_ctx()
                return None
            # `_propose` reads `dyn_sl.tensors` now, so a tail just rebuilt by
            # `dyn_sl.ingest(chunk)` feeds this rollout.
            pk, out = _propose(nxt_anchor, md)
            ev = [*out, drafter.f_rnn]
            ev.extend(x for x in drafter.ctx_k if x is not None)
            ev.extend(x for x in drafter.ctx_v if x is not None)
            mx.async_eval(*ev)
            return (pk, out)

        if emitted_total < max_tokens and anchor not in eos:
            pending = _submit_next_async(anchor, max_tokens - emitted_total)
        emitted_ids.append(first)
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
                        eff_max_T = cost_model.effective_max_T() if cost_model is not None else max_T
                        md = min(
                            draft_depth(ema_p1, eff_max_T, drafter.block_size, allow_d2=allow_d2),
                            rem_toks - 1,
                        )
                        if md >= 1:
                            pkind, pdata = _propose(anchor, md)
                if pkind == "dual":
                    if copy_idx is not None:
                        copy_idx.reset_streak()
                    a_mx, pa_mx, b_mx, pb_mx = pdata
                    mx.eval(a_mx, pa_mx, b_mx, pb_mx)
                    p_list = pa_mx.tolist()
                    draft_all = a_mx.tolist()
                    b_all = b_mx.tolist()
                    b_p_list = [float(x) for x in pb_mx.tolist()]
                    if not b_all or int(b_all[0]) == int(draft_all[1]):
                        b_p_list = []
                    if p_list:
                        ema_p1 = 0.65 * ema_p1 + 0.35 * float(p_list[0])
                    cur_short = cost_model.short if cost_model is not None else linear_short
                    cur_long = cost_model.long if cost_model is not None else linear_long
                    cur_draft_ms = cost_model.draft_ms if cost_model is not None else draft_ms
                    cur_max_T = cost_model.effective_max_T() if cost_model is not None else max_T
                    sel_kind, best_T, sel_parents = select_proposal(
                        p_list,
                        b_p_list[0] if b_p_list else 0.0,
                        ctx_now,
                        enable_fork=enable_fork,
                        alt_discount=alt_discount,
                        delta_tree=delta_tree,
                        linear_short=cur_short,
                        linear_long=cur_long,
                        draft_ms=cur_draft_ms,
                        max_T=min(cur_max_T, rem_toks),
                        conf_scale=conf_scale,
                        b_probs=b_p_list if b_p_list else None,
                    )
                    if sel_kind == "serial":
                        kind = "serial"
                    elif sel_kind == "linear":
                        kind = "linear"
                        draft_list = draft_all[:best_T]
                        draft_gpu = a_mx[:best_T]
                    else:
                        kind = "tree"
                        la, lb = tree_shapes[sel_parents]
                        draft_list = dual_tree_draft(la, lb, draft_all, b_all)
                        draft_gpu = mx.array(np.array(draft_list, dtype=np.int32))
                        tspec = tree_specs[sel_parents]
                elif pkind == "lin":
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
                    cur_short = cost_model.short if cost_model is not None else linear_short
                    cur_long = cost_model.long if cost_model is not None else linear_long
                    cur_draft_ms = cost_model.draft_ms if cost_model is not None else draft_ms
                    cur_max_T = cost_model.effective_max_T() if cost_model is not None else max_T
                    sel_kind, best_T, sel_parents = select_proposal(
                        p_list,
                        top2_prob,
                        ctx_now,
                        enable_fork=enable_fork,
                        alt_discount=alt_discount,
                        delta_tree=delta_tree,
                        linear_short=cur_short,
                        linear_long=cur_long,
                        draft_ms=cur_draft_ms,
                        max_T=min(cur_max_T, rem_toks),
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
                if dyn_sl is not None:
                    dyn_sl.ingest([nxt], min_batch=16)
                pending = _submit_next_async(anchor, max_tokens - emitted_total)
                tend = time.perf_counter()
                if cost_model is not None:
                    cost_model.observe(1, ctx_now, 1000 * (tend - tv0), 1000 * (tv0 - tr0))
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
                emitted_ids.append(nxt)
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
            if dyn_sl is not None and chunk:
                dyn_sl.ingest(chunk, min_batch=16)

            pending = _submit_next_async(anchor, max_tokens - emitted_total)
            tend = time.perf_counter()
            if cost_model is not None:
                cost_model.observe(
                    block_size,
                    ctx_now,
                    1000 * (tend - tv0),
                    0.0 if is_copy_round else 1000 * (tv0 - tr0),
                )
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
                emitted_ids.extend(chunk)
                yield chunk
    finally:
        kept = False
        if cache is not None and emitted_ids and hasattr(prompt_cache, "offer_live"):
            # The cache holds the prompt and every emitted token but the last.
            kept = prompt_cache.offer_live(
                [*prompt_ids, *emitted_ids[:-1]], cache, drafter
            )
        if not kept and cache is not None and hasattr(cache, "close"):
            cache.close()
        mx.set_wired_limit(old_wire)
