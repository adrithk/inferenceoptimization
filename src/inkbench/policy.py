"""Pinned EAGLE-2 integration. Only the proposal, never target acceptance, changes."""

import hashlib
import inspect
import math
import statistics
from collections import defaultdict
from functools import lru_cache

SHA = "2ae05a8df525646d58267dcefc9cd76268df2c87e33a20d15032c65b673c0a9d"


def bucket(ctx):
    return str(max(n for n in (0, 512, 1024, 2048, 4096, 8192, 16384) if n <= ctx))


def calibrate(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "copy" or r.get("skip"):
            continue
        total = r["total_ms"]
        if math.isfinite(total) and total > 0:
            groups[bucket(r["ctx"]), r["kind"] + str(r["positions"])].append(total)
    table = defaultdict(dict)
    for (b, k), v in groups.items():
        if len(v) >= 3:
            table[b][k] = statistics.median(v)
    if not table:
        raise ValueError("Need at least three full rounds of one shape to calibrate")
    return dict(
        table=dict(table), counts={b + ":" + k: len(v) for (b, k), v in groups.items()}
    )


def choose(table, ctx, anchor, toks, parents, probs, cap, default, kw):
    costs = table.get(bucket(ctx))
    if not costs or cap <= 1:
        return default(anchor, toks, parents, probs, **kw)
    depth = [0]
    for p in parents:
        depth.append(depth[p] + 1)
    order = sorted(range(len(toks)), key=lambda i: (-probs[i], depth[i + 1], i))

    # Fall back to scaled upstream timing where a shape has insufficient observations.
    def prior(k, t):
        penalty = (
            0
            if k != "tree"
            else kw["tree_ovh_ms"] + (0 if t <= 8 else 2.2 if t <= 12 else 7.5)
        )
        return kw["verify_ms"][t] + kw["draft_ms"] + penalty

    ratios = [
        v
        / prior(key.rstrip("0123456789"), int(key.lstrip("abcdefghijklmnopqrstuvwxyz")))
        for key, v in costs.items()
    ]
    scale = statistics.median(ratios)
    best = 1
    expected = 1.0
    linear = True
    rate = 1 / costs.get("serial1", scale * prior("serial", 1))
    for t, i in enumerate(order[: cap - 1], 2):
        expected += probs[i]
        linear = linear and depth[i + 1] == t - 1
        kind = "linear" if linear else "tree"
        ms = costs.get(kind + str(t), scale * prior(kind, t))
        if expected / ms > rate:
            rate = expected / ms
            best = t
    if best == 1:
        return [int(anchor)], None
    # Keep ancestor order, then canonical parent grouping within each depth.
    ids = [anchor]
    par = [-1]
    mapping = {0: 0}
    chosen = order[: best - 1]
    for d in sorted({depth[i + 1] for i in chosen}):
        level = sorted(
            (i for i in chosen if depth[i + 1] == d),
            key=lambda i: (mapping[parents[i]], -probs[i], i),
        )
        for i in level:
            par.append(mapping[parents[i]])
            mapping[i + 1] = len(ids)
            ids.append(toks[i])
    return ids, (None if par == list(range(-1, best - 1)) else tuple(par))


class Control:
    def __init__(self, table=None, skip=False, trace=None, synthetic=None):
        self.table = table
        self.skip = skip
        self.trace = trace
        self.synthetic = synthetic
        self.ctx = 0
        self.bad = 0
        self.cooldown = 0
        self.copy_limit = None
        self.probs = []

    def before(self, ctx):
        self.ctx = ctx
        self.probs = []
        self.skipped = self.cooldown > 0
        if self.skipped:
            self.cooldown -= 1
        return self.skipped

    def select(self, default, anchor, toks, parents, probs, **kw):
        if self.trace is not None:
            self.probs = probs
        if self.synthetic is not None:
            value = self.synthetic
            self.synthetic = None
            return value
        if self.table:
            return choose(
                self.table,
                self.ctx,
                anchor,
                toks,
                parents,
                probs,
                kw["max_T"],
                default,
                kw,
            )
        return default(anchor, toks, parents, probs, **kw)

    def record(self, kind, t, matched, committed, start, verification, end):
        if self.skip and kind != "copy" and not self.skipped:
            self.bad = self.bad + 1 if matched == 0 else 0
            if self.bad >= 3:
                self.cooldown = 4
                self.bad = 0
        if self.trace is not None:
            self.trace.append(
                dict(
                    ctx=self.ctx,
                    kind=kind,
                    positions=t,
                    proposed=t - 1,
                    accepted=matched,
                    committed=committed,
                    skip=self.skipped and kind == "serial",
                    confidence=self.probs,
                    total_ms=1000 * (end - start),
                    proposal_ms=1000 * (verification - start),
                    verify_commit_ms=1000 * (end - verification),
                )
            )


def transform(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise RuntimeError("Incompatible upstream generation loop: " + old[:55])
        source = source.replace(old, new)

    edit(
        "    th_state: _ThinkCapState | None,",
        "    th_state: _ThinkCapState | None,\n    control,",
    )
    edit(
        "            if is_copy_round:\n                draft_gpu",
        """            skip_now = control.before(cache.seq_len)
            if skip_now and not is_copy_round:
                kind = "serial"
                if copy_idx is not None:
                    copy_idx.reset_streak()
            elif is_copy_round:
                if control.copy_limit is not None:
                    copy_draft = copy_draft[:control.copy_limit]
                draft_gpu""",
    )
    edit(
        "draft_sel, tree_parents = select_optimal_eagle2_subtree(",
        "draft_sel, tree_parents = control.select(select_optimal_eagle2_subtree,",
    )
    edit(
        '            if kind == "serial":',
        '            verification = time.perf_counter()\n            if kind == "serial":',
    )
    edit(
        "                yield ser_chunk",
        "                control.record(kind,1,0,len(ser_chunk),tr0,verification,time.perf_counter())\n                yield ser_chunk",
    )
    edit(
        "            if chunk:\n                yield chunk",
        """            control.record('copy' if is_copy_round else kind,block_size,k_match,n_emitted,tr0,verification,time.perf_counter())
            if chunk:
                yield chunk""",
    )
    return source


@lru_cache
def patched():
    import runtime_mlx.inkling.generate as g

    with open(g.__file__, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise RuntimeError("Revalidate policy against pinned upstream")
    scope = vars(g).copy()
    code = transform(inspect.getsource(g._stream_dspark_eagle2))
    exec(compile(code, "<inkbench.eagle2>", "exec"), scope)
    return scope["_stream_dspark_eagle2"]
