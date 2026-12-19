"""Multi-turn prefix KV-cache reuse for `inkling agent` and `inkling serve`.

A `PrefixSession` lives for one conversation and plugs into the pinned
runtime's `_prefill_prompt(..., prompt_cache=...)` hook, so the decoders
(`m5_decode.stream`, upstream `stream_serial` / `stream_dspark`) prefill only
the tokens a turn adds.

Two kinds of state are kept, both exact-prefix only:

- **Snapshot** (always): after prefilling `prompt[:-1]`, an evaluated clone of
  the target cache plus the drafter context. Every agent step re-renders the
  whole chat, and the next prompt starts with the previous prompt token for
  token (the previous assistant turn's thinking is dropped, so its generated
  tokens are *not* a prefix), so the next turn restores the snapshot and
  prefills only the new assistant/tool/user messages.
- **Live** (decoders that call `offer_live`): the cache left after
  generation, covering `prompt + emitted[:-1]`. It is reused without a copy
  when the next prompt continues the generated tokens verbatim (no stripped
  thinking, e.g. `effort=none` turns).

Neither can be rolled back: sliding-window layers keep only the last 1024 keys
and the short-conv layers only their last taps, so a prompt that diverges
inside a stored sequence gets a fresh prefill instead.

Exactness: with `prefill_chunk <= 32` every FastModel kernel is bit-exact to
`T = 1`, so KV and conv state do not depend on where chunks start, and reusing
a prefix yields the same state, logits and greedy tokens as prefilling from
token 0. Larger chunks (the neural-accelerator prefill path) are only
reproducible for identical chunk boundaries, so the session then snapshots at
multiples of `prefill_chunk` (a reused prefill sees the same absolute chunk
grid as a fresh one) and keeps no live cache (its decoded positions were
computed by `T <= 32` kernels a fresh prefill would not use).

Snapshots are consumed when used (the restored cache *becomes* the working
cache and is cloned again at the new prompt end), so at most one working cache
plus `max_entries` snapshots exist at once. A snapshot that would push active
Metal memory past `ram_limit` (~0.48 GB per snapshot at 6K context on the 16 GB
machine) is written straight from the working cache to a private temporary
file instead (no RAM copy) and loaded back when reused. Benchmarks never pass
a session.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from collections.abc import Sequence
from typing import Any

DEFAULT_MAX_CONTEXT = 8192
DEFAULT_MIN_TOKENS = 64
DEFAULT_MAX_ENTRIES = 2
# Active Metal bytes a RAM snapshot may bring the process to; the final prefill
# chunk and decode add up to ~0.4 GB on top (peak budget 10.5 GB).
DEFAULT_RAM_LIMIT = int(float(os.environ.get("INKLING_PREFIX_RAM_GB", "9.9")) * 1e9)

# Inkling2Cache attributes that are per-slot lists of arrays.
_ARRAY_LISTS = (
    "keys", "values", "kv_f16", "kv_u8", "kv_q4_sc", "kv_q8_i8", "kv_q8_sc",
    "kv_k_u8", "kv_v_u8", "kv_k_sc", "kv_v_sc",
)
_SPEC_FIELDS = ("_spec_kv_full", "_spec_conv_full", "_spec_conv_pair")


def _close(cache) -> None:
    if cache is not None and hasattr(cache, "close"):
        cache.close()


def _close_entry(e: dict[str, Any]) -> None:
    _close(e.get("cache"))
    path = e.get("path")
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass


def _has_array(x) -> bool:
    import mlx.core as mx

    if isinstance(x, mx.array):
        return True
    if isinstance(x, (list, tuple)):
        return any(_has_array(v) for v in x)
    if isinstance(x, dict):
        return any(_has_array(v) for v in x.values())
    return False


def _spill_cache(cache, drafter, path: str) -> dict[str, Any] | None:
    """Write the cache (and drafter context) arrays to `path` without copying them.

    Returns the array-free skeleton needed to rebuild the cache, or None when
    it holds state this cannot persist (the caller then keeps a RAM clone)."""
    import mlx.core as mx

    d = cache.__dict__
    if (
        getattr(cache, "_spec_recording", False)
        or any(x is not None for x in d.get("kv_disk_lru", ()))
        or d.get("l18_state") is not None
        or "conv_states" not in d
    ):
        return None
    handled = set(_ARRAY_LISTS) | {"conv_states", "kv_disk_lru", "l18_state", *_SPEC_FIELDS}
    if any(_has_array(v) for k, v in d.items() if k not in handled):
        return None
    arrays: dict[str, Any] = {}
    for name in _ARRAY_LISTS:
        for i, a in enumerate(d.get(name, ())):
            if a is not None:
                arrays[f"c.{name}.{i}"] = a
    for i, row in enumerate(d["conv_states"]):
        for j, a in enumerate(row):
            if a is not None:
                arrays[f"c.conv.{i}.{j}"] = a
    dstate = None
    if drafter is not None:
        for i, a in enumerate(drafter.ctx_k):
            if a is not None:
                arrays[f"d.k.{i}"] = a
        for i, a in enumerate(drafter.ctx_v):
            if a is not None:
                arrays[f"d.v.{i}"] = a
        if drafter.f_rnn is not None:
            arrays["d.f_rnn"] = drafter.f_rnn
        dstate = dict(
            n=len(drafter.ctx_k),
            _ctx_cur=list(drafter._ctx_cur),
            _ctx_cap=list(drafter._ctx_cap),
            ctx_len=drafter.ctx_len,
        )
    mx.eval(*arrays.values())
    mx.save_safetensors(path, arrays)
    skel = {}
    for k, v in d.items():
        if k in _ARRAY_LISTS:
            skel[k] = len(v)
        elif k == "conv_states":
            skel[k] = [len(r) for r in v]
        elif k in _SPEC_FIELDS or k in ("kv_disk_lru", "l18_state"):
            continue
        elif isinstance(v, list):
            skel[k] = list(v)
        else:
            skel[k] = v
    return dict(type=type(cache), fields=skel, n_slots=len(d["conv_states"]), drafter=dstate)


def _load_spilled(meta: dict[str, Any], path: str, drafter):
    import mlx.core as mx

    loaded = mx.load(path)
    cache = object.__new__(meta["type"])
    d = cache.__dict__
    for k, v in meta["fields"].items():
        if k in _ARRAY_LISTS:
            d[k] = [loaded.get(f"c.{k}.{i}") for i in range(v)]
        elif k == "conv_states":
            d[k] = [[loaded.get(f"c.conv.{i}.{j}") for j in range(n)] for i, n in enumerate(v)]
        elif isinstance(v, list):
            d[k] = list(v)
        else:
            d[k] = v
    n = meta["n_slots"]
    d["kv_disk_lru"] = [None] * n
    d["l18_state"] = None
    d["_spec_kv_full"] = [None] * n
    d["_spec_conv_full"] = [[None, None, None, None] for _ in range(n)]
    d["_spec_conv_pair"] = [[None, None, None, None] for _ in range(n)]
    mx.eval(*[a for a in loaded.values()])
    if drafter is not None and meta["drafter"] is not None:
        ds = meta["drafter"]
        drafter.restore_context(
            dict(
                ctx_k=[loaded.get(f"d.k.{i}") for i in range(ds["n"])],
                ctx_v=[loaded.get(f"d.v.{i}") for i in range(ds["n"])],
                _ctx_cur=ds["_ctx_cur"],
                _ctx_cap=ds["_ctx_cap"],
                ctx_len=ds["ctx_len"],
                f_rnn=loaded.get("d.f_rnn"),
            )
        )
    return cache


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class PrefixSession:
    """Prefix KV reuse across turns of one conversation (see module docstring).

    `max_context` bounds the prompt plus generation budget a session will
    hold state for (16 GB unified memory); past it the session clears itself
    and the turn prefills from scratch. `min_tokens` skips snapshots of tiny
    prompts (warmups, title requests). Up to `max_entries` snapshots are kept,
    least recently used evicted first, so one side request (e.g. a client's
    title generation) does not evict the main conversation.
    """

    def __init__(
        self,
        *,
        max_context: int = DEFAULT_MAX_CONTEXT,
        min_tokens: int = DEFAULT_MIN_TOKENS,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        ram_limit: int | None = DEFAULT_RAM_LIMIT,
    ):
        self.max_context = int(max_context)
        self.min_tokens = int(min_tokens)
        self.max_entries = int(max_entries)
        self.ram_limit = ram_limit
        self._spill_dir: str | None = None
        self._snaps: list[dict[str, Any]] = []
        self._live: dict[str, Any] | None = None
        self._owner: tuple[Any, Any] | None = None
        self._clock = 0
        self._align = 1
        self.last_reused = 0
        self.last_source: str | None = None
        self.stats = dict(
            turns=0, snapshot_hits=0, live_hits=0, misses=0, reused_tokens=0, spilled=0
        )

    # -- bookkeeping -------------------------------------------------------

    def __len__(self) -> int:
        return len(self._snaps)

    def __bool__(self) -> bool:  # an empty session is still a session
        return True

    @property
    def has_live(self) -> bool:
        return self._live is not None

    def clear(self) -> None:
        """Drop every snapshot and the live cache (`/clear`, compaction, reset)."""
        for e in self._snaps:
            _close_entry(e)
        self._snaps.clear()
        self._drop_live()
        self._owner = None

    def close(self) -> None:
        """`clear()` and remove the spill directory."""
        self.clear()
        if self._spill_dir is not None:
            shutil.rmtree(self._spill_dir, ignore_errors=True)
            self._spill_dir = None

    def _drop_live(self) -> None:
        if self._live is not None:
            _close(self._live["cache"])
        self._live = None

    def admit(self, n_prompt: int, max_tokens: int) -> bool:
        """Whether a turn of `n_prompt + max_tokens` tokens may use the session.

        Clears the session when it may not, so a long turn never runs next to
        retained snapshots."""
        if n_prompt + max_tokens > self.max_context:
            self.clear()
            return False
        return True

    def _bind(self, m, drafter) -> None:
        owner = (m, drafter)
        if self._owner is None or any(a is not b for a, b in zip(owner, self._owner)):
            self.clear()
            self._owner = owner

    def _take_snapshot(self, ids: list[int], drafting: bool) -> dict[str, Any] | None:
        best = None
        for e in self._snaps:
            n = len(e["tokens"])
            if e["drafter"] != drafting or n > len(ids) - 1:
                continue
            if (best is None or n > len(best["tokens"])) and ids[:n] == e["tokens"]:
                best = e
        if best is not None:
            self._snaps.remove(best)
        return best

    def _store(self, tokens: list[int], cache, drafter) -> None:
        if self.max_entries <= 0 or len(tokens) < self.min_tokens:
            return
        # A snapshot this one extends can never be the better match again.
        kept = []
        for e in self._snaps:
            n = len(e["tokens"])
            if n <= len(tokens) and tokens[:n] == e["tokens"]:
                _close_entry(e)
            else:
                kept.append(e)
        kept.sort(key=lambda e: e["used"], reverse=True)
        for e in kept[self.max_entries - 1 :]:
            _close_entry(e)
        self._snaps = kept[: self.max_entries - 1]
        self._clock += 1
        entry = dict(tokens=list(tokens), drafter=drafter is not None, used=self._clock)
        if self._must_spill(cache, drafter):
            path = os.path.join(self._spill_path(), f"snap{self._clock}.safetensors")
            meta = _spill_cache(cache, drafter, path)
            if meta is not None:
                self.stats["spilled"] += 1
                self._snaps.append(dict(entry, cache=None, path=path, meta=meta))
                return
        self._snaps.append(
            dict(
                entry,
                cache=cache.clone(),
                dstate=drafter.context_state() if drafter is not None else None,
            )
        )

    def _must_spill(self, cache, drafter) -> bool:
        if self.ram_limit is None:
            return False
        import mlx.core as mx

        need = sum(int(a.nbytes) for a in cache.state)
        if drafter is not None:
            need += sum(
                int(a.nbytes)
                for a in (*drafter.ctx_k, *drafter.ctx_v, drafter.f_rnn)
                if a is not None
            )
        return mx.get_active_memory() + need > self.ram_limit

    def _spill_path(self) -> str:
        if self._spill_dir is None:
            self._spill_dir = tempfile.mkdtemp(prefix="inkling-prefix-")
            os.chmod(self._spill_dir, 0o700)
            atexit.register(shutil.rmtree, self._spill_dir, True)
        return self._spill_dir

    def _restore(self, e: dict[str, Any], drafter):
        """Working cache from a consumed snapshot entry (drafter restored too)."""
        if e.get("path"):
            try:
                return _load_spilled(e["meta"], e["path"], drafter)
            finally:
                _close_entry(e)
        if drafter is not None:
            drafter.restore_context(e["dstate"])
        return e["cache"]

    # -- runtime hooks -----------------------------------------------------

    def prefill(
        self,
        m,
        prompt_ids: Sequence[int],
        *,
        ordered: bool,
        prefill_chunk: int | None = 32,
        tap_visits: tuple[int, ...] = (),
        drafter=None,
    ):
        """`PromptCache.prefill` protocol: `(out, cache, taps, taps_start, reused)`.

        With `drafter`, its context covers every prompt token except the
        returned `taps`, which the caller pushes at `taps_start`."""
        from runtime_mlx.inkling.generate import _prefill, _prefill_prompt

        ids = [int(t) for t in prompt_ids]
        n = len(ids)
        drafting = drafter is not None
        self.stats["turns"] += 1
        self._bind(m, drafter)
        align = int(prefill_chunk) if prefill_chunk and int(prefill_chunk) > 32 else 1
        if align != self._align:
            self.clear()
            self._owner = (m, drafter)
            self._align = align

        source = None
        start = 0
        cache = None
        live, self._live = self._live, None
        if live is not None:
            k = len(live["tokens"])
            if (
                (live["drafter"] is not None) == drafting
                and k <= n - 1
                and ids[:k] == live["tokens"]
            ):
                # The live cache extends every snapshot it was built from.
                cache, start, source = live["cache"], k, "live"
                if drafting:
                    drafter.restore_context(live["drafter"])
            else:
                _close(live["cache"])
        if cache is None:
            snap = self._take_snapshot(ids, drafting)
            if snap is not None:
                cache = self._restore(snap, drafter)
                start, source = len(snap["tokens"]), "snapshot"

        if cache is None and n - 1 < max(1, self.min_tokens):
            self.stats["misses"] += 1
            self.last_reused, self.last_source = 0, None
            return _prefill_prompt(
                m, ids, ordered=ordered, prefill_chunk=prefill_chunk,
                prompt_cache=None, tap_visits=tap_visits, drafter=drafter,
            )
        if cache is None:
            cache = m.make_cache()
            if drafting:
                drafter.reset()

        # Snapshot point: the prompt minus its last token, rounded down to the
        # chunk grid when chunk boundaries matter (stored snapshots sit on it).
        snap = ((n - 1) // align) * align
        if start < snap:  # prefill up to the snapshot point, then snapshot
            _, cache, taps, taps_start = _prefill(
                m, ids[start:snap], cache, ordered=False, prefill_chunk=prefill_chunk,
                tap_visits=tap_visits, drafter=drafter, pos0=start, output_head=False,
            )
            if drafting:
                drafter.push_context(taps, start_pos=taps_start)
        if snap > 0:
            self._store(ids[:snap], cache, drafter)
        out, cache, taps, taps_start = _prefill(
            m, ids[snap:], cache, ordered=ordered, prefill_chunk=prefill_chunk,
            tap_visits=tap_visits, drafter=drafter, pos0=snap,
        )
        if source is None:
            self.stats["misses"] += 1
        else:
            self.stats[f"{source}_hits"] += 1
            self.stats["reused_tokens"] += start
        self.last_reused, self.last_source = start, source
        return out, cache, taps, taps_start, start

    def offer_live(self, tokens: Sequence[int], cache, drafter=None) -> bool:
        """Keep the cache a decoder finished with, covering exactly `tokens`.

        Returns False (and the caller should close `cache` itself) when the
        state is not a clean committed prefix (mid-verify, length mismatch, a
        drafter whose context lags the target cache) or when large prefill
        chunks make decoded positions irreproducible by a fresh prefill."""
        toks = [int(t) for t in tokens]
        if (
            cache is None
            or self._align > 1
            or getattr(cache, "_spec_recording", False)
            or int(getattr(cache, "seq_len", -1)) != len(toks)
            or len(toks) < self.min_tokens
            or len(toks) > self.max_context
            or self._owner is None
        ):
            return False
        if drafter is not None and int(getattr(drafter, "ctx_len", -1)) != len(toks):
            return False
        self._drop_live()
        self._live = dict(
            tokens=toks,
            cache=cache,
            drafter=drafter.context_state() if drafter is not None else None,
        )
        return True

    def summary(self) -> str:
        if self.last_source is None:
            return "prefix miss"
        return f"prefix {self.last_source} hit {self.last_reused} tok"
