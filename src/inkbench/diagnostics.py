"""Optional diagnostic passes. None of these timings qualify as headline inference."""

import json
import random

from . import LOCAL, policy
from .analysis import traffic


def sizes(side):
    """Infer bytes per expert from the actual packed code boundaries plus scales."""
    starts = side.exp_code_off.reshape(-1).tolist()
    ends = sorted(set(starts) | {side.codes.size - 4})
    if len(ends) != len(starts) + 1:
        raise ValueError("unexpected expert slab layout")
    spans = dict(zip(ends, ends[1:]))
    formats = side._kern_fid.reshape(-1).tolist()
    rows = side.m_rows // side.n_rg
    blocks = [
        4 * (spans[s] - s) + (rows * side.n_cols // 16 + 4 if f == 7 else 2 * rows)
        for s, f in zip(starts, formats)
    ]
    return [sum(blocks[i : i + side.n_rg]) for i in range(0, len(blocks), side.n_rg)]


def route_rounds(rows):
    """Undo serial async lookahead and align 48 layer visits with each yield."""
    # Serial can enqueue two steps before the second yield and none at the last.
    paths = [visit for batch in rows["expert_routes"][1:] for visit in batch]
    commits = rows["emitted"][1:]
    if len(paths) != 48 * len(commits):
        raise ValueError("route trace does not cover every decode round")
    ctx = rows["context"]
    for i, count in enumerate(commits):
        group = paths[i * 48 : (i + 1) * 48]
        widths = {len(ids) for ids in group}
        if len(widths) != 1 or len(group[0]) % 8 or not group[0]:
            raise ValueError("inconsistent expert route shape")
        if rows.get("rounds") and rows["rounds"][i]["committed"] != count:
            raise ValueError("route commits disagree with stream")
        yield ctx, count, group
        ctx += count


def traffic_estimate(model, rows):
    """Approximate logical bytes. Dense weight sample once per visit. No cache assumption."""
    tables = []
    for layer in model.layers:
        m = layer.moe
        tables.append([a + b for a, b in zip(sizes(m.gu_unified), sizes(m.dn_unified))])
    visits = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    linear = []
    for i in range(24):
        meta = json.loads((LOCAL / "weights" / f"layer_{i:02}_meta.json").read_text())
        linear.append(
            sum(
                int(r["m"] * r["n"] * r["k"] / 8) + 2 * r["m"]
                for r in meta["linears"].values()
            )
        )
    dense = (
        sum(linear[i] for i in visits)
        + (LOCAL / "weights/head_packed.safetensors").stat().st_size
    )
    local = set(
        json.loads((LOCAL / "weights/config.json").read_text())["text_config"][
            "local_layer_ids"
        ]
    )
    estimates = []
    for ctx, commits, paths in route_rounds(rows):
        counts = [traffic(ids, tables[i]) for ids, i in zip(paths, visits)]
        shape = {k: sum(c[k] for c in counts) for k in ("unique", "grouped", "naive")}
        # One FP16 key/value scan per visit. No claims about physical DRAM reads.
        kv = 4096 * sum(min(1024, ctx) if i in local else ctx for i in visits)
        modeled = (dense + kv + shape["grouped"]) / commits
        estimates.append(
            dict(
                ctx=ctx,
                expert_bytes=shape,
                commits=commits,
                positions=len(paths[0]) // 8,
                linear_and_head=dense,
                kv=kv,
                proxy_bytes_per_commit=modeled,
                peak_bandwidth_proxy_tps=153e9 / modeled,
            )
        )
    return estimates


def top_two(engine, ids, prefix):
    """Recompute the serial logit margin only at the first divergence."""
    import numpy as np
    from runtime_mlx.inkling.generate import _prefill_prompt, _unwrap_model

    m = _unwrap_model(engine.rt.model)
    logits, cache, *_ = _prefill_prompt(
        m, ids, ordered=True, prefill_chunk=engine.chunk, prompt_cache=None
    )
    try:
        for token in prefix:
            logits, cache = m.forward_ordered_logits([token], cache=cache)
        scores = np.asarray(logits[0, -1].astype(engine.mx.float32)).flatten()
        best = np.argsort(-scores)[:2]
        vals = scores[best]
        cap = m.lm_head.cap
        if cap:
            vals = cap * np.tanh(vals / cap)
        return dict(
            top_ids=np.asarray(m.lm_head.order_mx).reshape(-1)[best].tolist(),
            top_logits=vals.tolist(),
            margin=float(vals[0] - vals[1]),
        )
    finally:
        if hasattr(cache, "close"):
            cache.close()


class PrefixProbe(policy.Control):
    """Restore the same prefix by replaying serial steps with taps before trying one action."""

    def __init__(self, pos, cap):
        super().__init__(trace=[])
        self.remaining = pos
        self.cap = cap

    def before(self, ctx):
        super().before(ctx)
        self.skipped = self.remaining > 0 or self.cap == 1
        self.remaining -= 1
        return self.skipped

    def select(self, default, anchor, toks, parents, probs, **kw):
        kw["max_T"] = min(self.cap, kw["max_T"])
        return super().select(default, anchor, toks, parents, probs, **kw)


def probes(engine, text, n, reps, ctx):
    from runtime_mlx.inkling.generate import _unwrap_model

    from . import host
    from .engine import digest
    from .prompts import prompt_ids

    ids = prompt_ids(engine.rt, text, ctx)
    base = engine.run(text, ctx=ctx, n=n + 1)
    if not base["valid"]:
        raise ValueError("unstable reference")
    reference = base["ids"]
    horizon = len(reference) - 1
    if horizon < 1:
        raise ValueError("prompt stopped immediately")

    def state(i):
        return digest([engine.token, ids, reference[: i + 1], "canonical-taps-no-copy"])

    order = [(i, c) for i in range(horizon) for c in (1, 3, 4, 8, 16)]
    rng = random.Random(2718)
    for rep in range(-1, reps):
        rng.shuffle(order)
        for pos, cap in order:
            ctl = PrefixProbe(pos, cap)
            before = host.sample()
            it = policy.patched()(
                _unwrap_model(engine.rt.model),
                engine.rt.drafter,
                ids,
                max_tokens=horizon + 1,
                eos=engine.eos,
                control=ctl,
                th_state=None,
                prefill_chunk=engine.chunk,
                enable_wide_copy=False,
            )
            seen = []
            try:
                for _ in range(pos + 2):
                    seen.extend(next(it))
                engine.mx.synchronize()
            finally:
                it.close()
            if host.issues(before, host.sample()):
                raise RuntimeError("unstable oracle sample")
            if rep < 0 or seen != reference[: len(seen)]:
                continue
            last = ctl.trace[-1]
            yield dict(
                prefix=pos,
                action=f"cap{cap}",
                advance=last["committed"],
                elapsed_s=last["total_ms"] / 1000,
                state_hash=state(pos),
                next_state_hash=state(pos + last["committed"]),
                rep=rep,
                horizon=horizon,
                shape=last["kind"],
                positions=last["positions"],
            )
