"""Paired statistics and conditional upper bounds. Standard library only."""

import math
import random
import re
import statistics as st
from collections import Counter, defaultdict


def traffic(routes, packed_bytes):
    """One logical layer visit, across all verification positions."""
    counts = Counter(routes)
    return {
        label: sum(weight(c) * packed_bytes[e] for e, c in counts.items())
        for label, weight in [
            ("unique", lambda c: 1),
            ("grouped", lambda c: (c + 3) // 4),
            ("naive", lambda c: c),
        ]
    }


def amdahl(fraction, speedup=math.inf):
    if not 0 <= fraction <= 1 or not speedup > 0:
        raise ValueError("invalid fraction or speedup")
    remaining = 1 - fraction + fraction / speedup
    return 1 / remaining if remaining else math.inf


def oracle(probes, n_tokens, *, decisions=False):
    """Shortest conditional path over measured legal transitions, never invent missed edges."""
    edges = defaultdict(list)
    states = {}
    costs = defaultdict(list)
    if n_tokens < 1:
        raise ValueError("empty continuation")
    for r in probes:
        i = r["prefix"]
        j = i + r["advance"]
        cost = r["elapsed_s"]
        if not 0 <= i < j <= n_tokens or not (0 < cost < math.inf):
            raise ValueError("bad probe")
        for pos, h in [(i, r["state_hash"]), (j, r["next_state_hash"])]:
            if not h or states.setdefault(pos, h) != h:
                raise ValueError("incompatible prefix states")
        costs[i, j, r["action"]].append(cost)
    for (i, j, action), times in costs.items():
        edges[i].append((st.mean(times), j, action))
    dp = {n_tokens: 0}
    path = {}
    for i in reversed(range(n_tokens)):
        choices = [(t + dp[j], j, k) for t, j, k in edges[i] if j in dp]
        if choices:
            dp[i], j, k = min(choices)
            path[i] = (j, k)
    if 0 not in dp:
        raise ValueError("incomplete oracle path")
    result = []
    i = 0
    while i < n_tokens:
        j, k = path[i]
        result.append(dict(prefix=i, advance=j - i, action=k))
        i = j
    out = dict(elapsed_s=dp[0], path=result)
    if decisions:
        # Include positions skipped by the globally optimal path for the explorer.
        out["actions"] = {i: k for i, (_, k) in path.items()}
    return out


def verifier_info(rows):
    """Require one source fingerprint across all exact-mode trials in a result."""
    info = {}
    for r in rows:
        if not r.get("mode", r.get("config", "")).startswith("exact-"):
            continue
        key = r.get("verifier_revision")
        if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
            raise ValueError("missing or invalid verifier revision")
        if info.setdefault("verifier_revision", key) != key:
            raise ValueError("mixed verifier revisions")
    return info


def summarize(rows, base, candidate, draws=5000):
    pairs = defaultdict(dict)
    totals = defaultdict(lambda: [0, 0.0])
    if base == candidate:
        raise ValueError("use distinct arm labels for A/A")
    for r in rows:
        name = r["config"]
        if name not in (base, candidate):
            continue
        key = (r["category"], r["prompt_id"], r["context"], r["rep"])
        if name in pairs[key]:
            raise ValueError(f"duplicate {key}")
        if (
            not r["valid"]
            or r.get("issues")
            or r.get("diagnostic")
            or not (0 < r["decode_s"] < math.inf)
            or r["decode_tokens"] <= 0
        ):
            raise ValueError(f"invalid measurement {key}")
        pairs[key][name] = r
        totals[name][0] += r["decode_tokens"]
        totals[name][1] += r["decode_s"]
    if not pairs:
        raise ValueError("no paired rows")
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (cat, p, ctx, rep), pair in pairs.items():
        if len(pair) != 2:
            raise ValueError("missing paired run")
        a, b = pair[base], pair[candidate]
        for k in (
            "prompt_hash",
            "ids_hash",
            "decode_tokens",
            "machine",
            "max_tokens",
            "session",
        ):
            if a.get(k) != b.get(k):
                raise ValueError(f"unmatched {k} at {p}")
        if not a.get("ids_hash") or not a.get("prompt_hash"):
            raise ValueError("missing digest")
        groups[cat][p][ctx].append(math.log(a["decode_s"] / b["decode_s"]))
    values = {
        c: [st.mean(st.mean(x) for x in contexts.values()) for contexts in g.values()]
        for c, g in groups.items()
    }
    rng = random.Random(20261212)

    def stats(arrays):
        n = sum(map(len, arrays))
        center = math.exp(st.mean(map(st.mean, arrays)))
        result = dict(speedup=center, n_prompts=n, ci95=None, mde_fraction=None)
        if all(len(a) > 1 for a in arrays):
            sim = sorted(
                st.mean(st.mean(rng.choices(a, k=len(a))) for a in arrays)
                for _ in range(draws)
            )
            result.update(
                ci95=[math.exp(sim[int(draws * q)]) for q in (0.025, 0.975)],
                mde_fraction=math.expm1(2.8 * st.stdev(sim)),
            )
        return result

    return dict(
        base=base,
        candidate=candidate,
        n_pairs=len(pairs),
        **verifier_info(r for pair in pairs.values() for r in pair.values()),
        **stats(list(values.values())),
        aggregate_tps={k: n / t for k, (n, t) in totals.items()},
        by_category={k: stats([a]) for k, a in values.items()},
    )


def mismatch(ref, ids):
    i = next(
        (i for i, (a, b) in enumerate(zip(ref, ids)) if a != b), min(len(ref), len(ids))
    )
    if i == len(ref) == len(ids):
        return None
    return dict(index=i, ref=ref[i : i + 1], got=ids[i : i + 1], prefix=ref[:i])
