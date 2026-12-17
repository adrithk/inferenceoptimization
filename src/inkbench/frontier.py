"""Development-only EAGLE-2 replay. No routing collection inside cost measurements.

The next-token history is canonical: advance the cache and drafter one row at a time.
All smaller alternatives are projections of the same exact eight-position verification.
Check these against ordinary, independently scheduled target calls before fitting.
"""

from collections import defaultdict
import random
from pathlib import Path

import numpy as np

from . import host, policy
from .engine import Engine, digest, routing, write
from .exact import revision
from .forest import Forest, path_for
from .limits import HEAVY_SWAPOUTS
from .prompts import suite
from .results import condition

CAP = 8
SEED = 71297


class Mixed(policy.Control):
    """Balanced, shuffled blocks of verification widths. Discard a partial block only at EOS."""

    def __init__(self, seed):
        super().__init__(trace=[])
        self.rng = random.Random(seed)
        self.queue = []
        self.chosen = []

    def select(self, default, anchor, toks, parents, probs, **kw):
        if not self.queue:
            self.queue = self.rng.sample(range(1, CAP + 1), CAP)
        width = min(self.queue.pop(), kw["max_T"])
        ids, par, _ = Forest(anchor, toks, parents, probs).select(width)
        self.chosen.append((ids, par))
        return ids, par


def shape(width, parents):
    if width == 1:
        return "serial"
    return "linear" if parents is None else "tree"


def mixed(engine, prompt, n, seed):
    """Run normal acceptance and commits. Times use the pinned generator's round clock."""
    ctl = Mixed(seed)
    generated = []
    stream = policy.patched()(
        engine.target("exact-nocopy"),
        engine.rt.drafter,
        prompt,
        max_tokens=n,
        eos=engine.eos,
        th_state=None,
        control=ctl,
        prefill_chunk=engine.chunk,
        enable_wide_copy=False,
    )
    try:
        for part in stream:
            generated.extend(part)
        engine.mx.synchronize()
    finally:
        stream.close()
    output = {}
    prefix = 0
    for (ids, par), r in zip(ctl.chosen, ctl.trace, strict=True):
        if (
            r["ctx"] != len(prompt) + prefix
            or r["positions"] != len(ids)
            or r["kind"] != shape(len(ids), par)
        ):
            raise RuntimeError("timing stream misalignment")
        output[prefix] = (ids, par, r["committed"], r["total_ms"], r["proposal_ms"])
        prefix += r["committed"]
    if prefix != len(generated) - 1:
        raise RuntimeError("inconsistent measured continuation")
    return generated, output


def counts(routes, indices):
    """Each logical visit has a separate plan. A fifth assignment starts a new work unit."""
    if routes.shape != (48, CAP, 8):
        raise ValueError("expected 48 layer visits, eight nodes and eight routes")
    slots = routes[:, indices, :].astype(np.int32)
    if np.any(slots < 0) or np.any(slots >= 128):
        raise ValueError("out-of-range expert")
    keys = slots + 128 * np.arange(48)[:, None, None]
    freq = np.bincount(keys.ravel())
    return int(np.count_nonzero(freq)), int(((freq + 3) // 4).sum())


def alternatives(forest, predictions, routes, remaining, observations, upstream):
    """Project a maximal block onto the ranked subtrees. Require the same greedy continuation."""
    _, _, original = forest.select(CAP)
    order = {u: i for i, u in enumerate(original)}
    limit = min(CAP, len(remaining))
    options = []
    for width in range(1, limit + 1):
        ids, par, nodes = forest.select(width)
        selected = [order[u] for u in nodes]
        path, committed = path_for(ids, par, [predictions[j] for j in selected])
        if committed != remaining[: len(committed)]:
            raise RuntimeError("projected verification disagrees with serial decoding")
        distinct, units = counts(routes, selected)
        matched, rejected = [], 0
        for rep, (actual, edges, n, ms, proposal) in observations:
            if len(actual) != width:
                continue
            if (actual, edges) != (ids, par):
                # A multistep drafter update can differ from the canonical one-row update.
                rejected += 1
                continue
            if n != len(path):
                raise RuntimeError(
                    "projected action disagrees with the live acceptance count"
                )
            matched.append([rep, ms, proposal])
        options.append(
            dict(
                width=width,
                shape=shape(width, par),
                advance=len(path),
                distinct=distinct,
                units=units,
                **forest.features(nodes),
                upstream=(ids, par) == upstream,
                samples=matched,
                unmatched=rejected,
            )
        )
    if sum(o["upstream"] for o in options) != 1:
        raise RuntimeError("missing capped upstream action")
    if sum(len(o["samples"]) + o["unmatched"] for o in options) != len(observations):
        raise RuntimeError("unaccounted timing observation")
    return options


def project(engine, prompt, reference, measured):
    from runtime_mlx.inkling.generate import _prefill_prompt
    from runtime_mlx.inkling.fast_kernels import make_tree_spec
    from runtime_mlx.inkling_codec import (
        M5_EAGLE2_DRAFT_MS_BY_BUCKETS,
        m5_verify_ms_for_ctx,
        select_optimal_eagle2_subtree,
    )

    mx, drafter = engine.mx, engine.rt.drafter
    m = engine.target("exact-nocopy")
    visits = drafter.target_layer_ids
    mb = min(5, m.lm_head.nb)
    head = m.lm_head.get_draft_head_batched_topk_probs(
        max_buckets=mb, bits=4, shortlist_ids=drafter.shortlist_ids
    )
    first, cache, taps, start, _ = _prefill_prompt(
        m,
        prompt,
        ordered=False,
        prefill_chunk=engine.chunk,
        prompt_cache=None,
        tap_visits=visits,
        drafter=drafter,
    )
    out = []
    try:
        if int(first[0, -1]) != reference[0]:
            raise RuntimeError("prefill mismatch")
        drafter.push_context(taps, start_pos=start)
        mx.eval(drafter.f_rnn)
        observed = []
        with routing(observed, exact=True):
            for prefix, token in enumerate(reference[:-1]):
                if prefix % 16 == 0 and host.thermal() in ("serious", "critical"):
                    raise RuntimeError("thermal stop")
                ctx = len(prompt) + prefix
                if cache.seq_len != ctx or drafter.ctx_len != ctx:
                    raise RuntimeError("incorrect canonical prefix")
                arrays = drafter.propose_eagle2_forest_gpu(
                    token,
                    m.embed,
                    head,
                    max_depth=7,
                    conf_gamma=1.0,
                    conf_scale=0.92,
                    alt_discount=0.65,
                    widths=(3, 3, 3, 2, 2, 1),
                )
                mx.eval(*arrays)
                forest_args = [token, *(x.tolist() for x in arrays)]
                forest = Forest(*forest_args)
                remaining = reference[prefix + 1 : prefix + 1 + CAP]
                upstream = select_optimal_eagle2_subtree(
                    *forest_args,
                    verify_ms=m5_verify_ms_for_ctx(ctx, max_T=CAP),
                    draft_ms=M5_EAGLE2_DRAFT_MS_BY_BUCKETS[mb],
                    max_T=len(remaining),
                )
                ids, parents, _ = forest.select(CAP)
                tree = None if parents is None else make_tree_spec(parents)
                cache.begin_spec_verify()
                predictions, cache, taps = m.forward_all_argmax(
                    mx.array(ids, dtype=mx.int32),
                    cache=cache,
                    tap_visits=visits,
                    tree_spec=tree,
                )
                if len(observed) != 48:
                    raise RuntimeError(
                        f"expected 48 expert plan snapshots, got {len(observed)}"
                    )
                routes = mx.stack(observed).reshape(48, CAP, 8)
                observed.clear()
                mx.eval(predictions, taps, routes)
                out.append(
                    alternatives(
                        forest,
                        predictions[0].tolist(),
                        np.asarray(routes),
                        remaining,
                        measured.get(prefix, []),
                        upstream,
                    )
                )
                # The root is always the first row, including for branching proposals.
                cache.commit_spec_verify(1, CAP)
                drafter.push_context(taps[:1], start_pos=ctx)
                mx.eval(drafter.f_rnn)
        mx.synchronize()
        if set(measured) - set(range(len(out))):
            raise RuntimeError("out-of-range measured prefix")
        return out
    finally:
        if hasattr(cache, "close"):
            cache.close()


def monitor(before, after):
    return condition(
        dict(before=before, after=after, issues=host.issues(before, after))
    )


def collect(path, limit=3, tokens=128, reps=2):
    tasks = suite("dev")
    if not 1 <= limit <= len(tasks) or tokens < 16 or reps < 1:
        raise ValueError("use 1–9 development prompts, >=16 tokens and >=1 repetition")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as out:
        engine = Engine("default", 32)
        write(
            out,
            dict(
                stage="frontier",
                version=1,
                diagnostic=True,
                machine=engine.machine,
                device_key=engine.token,
                verifier_revision=revision(),
                seed=SEED,
                tokens=tokens,
                prompts=[t[0] for t in tasks[:limit]],
                reps=reps,
                cap=CAP,
                chunk=engine.chunk,
                drafter=engine.drafter,
            ),
        )
        heavy = 0

        def guard(stage, info):
            nonlocal heavy
            print(stage, info["thermal"], info["issues"], flush=True)
            heavy = heavy + 1 if info["vm_delta"]["swapouts"] > HEAVY_SWAPOUTS else 0
            if (
                heavy >= 2
                or info["thermal"][-1] in ("serious", "critical")
                or "power" in info["issues"]
            ):
                raise RuntimeError("stop after sustained swap, thermal or power change")

        # Compile each width and initialize model residency outside the collected rounds.
        before = host.sample()
        mixed(engine, engine.rt.encode_prompt(tasks[0][2]), 40, SEED - 1)
        info = monitor(before, host.sample())
        write(out, dict(stage="warmup", **info))
        guard("warmup", info)
        for j, (pid, category, text) in enumerate(tasks[:limit]):
            prompt = engine.rt.encode_prompt(text)
            ref = engine.run(text, "serial", n=tokens)
            reference = ref["ids"]
            if len(reference) < 2 or ref["prompt_hash"] != digest(prompt):
                raise RuntimeError("missing serial reference")
            info = condition(ref)
            write(
                out,
                dict(
                    stage="reference",
                    prompt_id=pid,
                    category=category,
                    context=len(prompt),
                    prompt_hash=ref["prompt_hash"],
                    ids_hash=ref["ids_hash"],
                    horizon=len(reference) - 1,
                    decode_s=ref["decode_s"],
                    **info,
                ),
            )
            guard(pid + " serial", info)
            measured = defaultdict(list)
            for rep in range(reps):
                before = host.sample()
                generated, rounds = mixed(
                    engine, prompt, len(reference), SEED + j * reps + rep
                )
                info = monitor(before, host.sample())
                if generated != reference:
                    raise RuntimeError(f"mixed schedule diverged for {pid}")
                write(
                    out,
                    dict(
                        stage="mixed",
                        prompt_id=pid,
                        rep=rep,
                        rounds=len(rounds),
                        ids_hash=digest(generated),
                        **info,
                    ),
                )
                guard(f"{pid} mixed {rep}", info)
                for i, r in rounds.items():
                    measured[i].append((rep, r))

            before = host.sample()
            grid = project(engine, prompt, reference, measured)
            info = monitor(before, host.sample())
            write(out, dict(stage="projection", prompt_id=pid, grid=grid, **info))
            guard(pid + " projection", info)
            del ref, measured, grid
            engine.mx.clear_cache()
