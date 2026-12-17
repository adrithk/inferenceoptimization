"""Check actual greedy stream decisions and raw verification scores outside every timer."""

import hashlib
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import host
from .analysis import mismatch
from .bench import read
from .divergence import serial_history
from .engine import Engine, digest, write
from .profile import verification_shapes
from .projection_probe import expected_calls, row_control
from .results import condition, traffic
from .study import REPLAY

FULL = ("qkv", "out", "experts", "router", "messages", "head")
# The same corrections with the experts computed by one batch-invariant dispatch per kernel.
INVARIANT = (
    "qkv",
    "out",
    "invariant_experts",
    "router",
    "messages",
    "head",
    "attention",
)
# Every projection pinned to its single-token kernel in one dispatch per block. Message
# gates and attention still run one row at a time.
ALL_INVARIANT = (
    "invariant_dense",
    "invariant_experts",
    "router",
    "messages",
    "invariant_head",
    "attention",
)


# The one-dispatch set with each expert's weights decoded once for up to four slots.
GROUPED = tuple(
    "grouped_experts" if f == "invariant_experts" else f for f in ALL_INVARIANT
)

# The grouped set plus single-token input rotations for 13- to 32-token blocks.
ROTATED = (*GROUPED, "rotation")


def fingerprint(x):
    a = np.ascontiguousarray(x)
    if not np.isfinite(a).all() or not a.size:
        raise ValueError("empty or nonfinite score row")
    return (str(a.dtype), int(a.size), hashlib.sha256(a).hexdigest())


def serial_scores(engine, model, prompt, reference, order):
    state = serial_history(model, prompt, engine.chunk, reference, 1)
    rows = []
    for current, desired in zip(reference[:-1], reference[1:], strict=True):
        y, state = model.forward_ordered_logits([current], cache=state)
        a = np.asarray(y[0, 0])
        if int(order[a.argmax()]) != desired:
            raise RuntimeError(
                "serial ordered logits failed to reproduce the reference"
            )
        rows.append(fingerprint(a))
    return rows


def accepted_rows(width, count, tree, paths):
    """Each emitted token is predicted by its parent in the verification block."""
    if not 0 < count <= width or len(paths) != int(tree):
        raise ValueError("inconsistent number of committed nodes")
    if not tree:
        return list(range(count))
    path, block_width = paths[0]
    if (
        block_width != width
        or len(path) != count
        or path[0] != 0
        or any(i < 0 or i >= width for i in path)
        or path != sorted(set(path))
    ):
        raise ValueError("invalid committed tree path")
    return path


def observe(engine, model, prompt, order, row, families=(), *, ref=None):
    """Follow the actual committed path. Return fingerprints and IDs to the caller only."""
    from runtime_mlx.inkling.model import Inkling2Cache

    if host.thermal() in ("serious", "critical"):
        raise RuntimeError("thermal stop")
    engine.mx.synchronize()
    before = host.sample()
    stream = engine.stream(prompt, row["max_tokens"], row["mode"])
    captured, paths, rounds, observed = [], [], [], []
    commit = Inkling2Cache.commit_tree_verify

    def tree(cache, accepted_path, block_len):
        paths.append((list(accepted_path), block_len))
        return commit(cache, accepted_path, block_len)

    try:
        output = list(next(stream))
        if len(output) != 1 or (ref is not None and output != ref[:1]):
            raise RuntimeError("prefill diverged before the control")
        # Enter after prefill. The drafter and its shortlist never call this target head.
        with (
            row_control(engine.mx, model, families) as calls,
            verification_shapes(model) as shapes,
            patch.object(Inkling2Cache, "commit_tree_verify", tree),
        ):
            head = model.lm_head._ordered_logits

            def record(x):
                logits = head(x)
                captured.append(logits)
                return logits

            with patch.object(model.lm_head, "_ordered_logits", record):
                for chunk in stream:
                    if len(captured) != 1 or len(shapes) != 1:
                        raise RuntimeError(
                            "expected exactly one verification per yield"
                        )
                    width, branched = shapes.pop()
                    selected = accepted_rows(width, len(chunk), branched, paths)
                    paths.clear()
                    raw = np.asarray(captured.pop())
                    if raw.shape != (width, len(order)):
                        raise RuntimeError("unexpected target logits dimensions")
                    for index, token in zip(selected, chunk, strict=True):
                        if int(order[raw[index].argmax()]) != token:
                            raise RuntimeError(
                                "committed path disagrees with target scores"
                            )
                        observed.append(fingerprint(raw[index]))
                    rounds.append(
                        (
                            width,
                            branched,
                            len(chunk),
                            selected != list(range(len(chunk))),
                        )
                    )
                    output.extend(chunk)
                    if len(rounds) % 16 == 0 and host.thermal() in (
                        "serious",
                        "critical",
                    ):
                        raise RuntimeError("thermal stop")
            if captured or shapes or paths:
                raise RuntimeError("unconsumed target calls")
    finally:
        stream.close()
    engine.mx.synchronize()
    after = host.sample()
    blocks = sum(w > 1 for w, *_ in rounds)
    if calls != expected_calls(families, blocks):
        raise RuntimeError(f"incomplete row controls {calls}")
    if len(observed) + 1 != len(output):
        raise RuntimeError("missing committed score rows")
    metrics = dict(
        diagnostic=True,
        mode=row["mode"],
        controls=families,
        calls=calls,
        tokens=len(output),
        ids_hash=digest(output),
        scores_hash=digest(observed),
        rounds=len(rounds),
        widths=Counter(w for w, *_ in rounds),
        trees=sum(tree for _, tree, _, _ in rounds),
        nonprefix_paths=sum(branch for *_, branch in rounds),
        fewer_commits_than_positions=sum(k < w for w, _, k, _ in rounds),
        **condition(
            dict(before=before, after=after, issues=host.issues(before, after))
        ),
    )
    return metrics, output, observed


def check_stream(engine, model, prompt, ref, order, scores, row, families):
    metrics, output, observed = observe(
        engine, model, prompt, order, row, families, ref=ref
    )
    if not families and output != row["ids"]:
        raise RuntimeError("native stream changed since the source capture")
    error = mismatch(ref, output)
    first = error["index"] if error else None
    # Include the first unequal decision. Later scores can be conditioned on different IDs.
    n = min(len(observed), len(scores), first if first is not None else len(scores))
    changed = [i + 1 for i in range(n) if observed[i] != scores[i]]
    return dict(
        **metrics,
        first_difference=first,
        score_rows_compared=n,
        unequal_rows=len(changed),
        first_unequal_row=changed[0] if changed else None,
    )


def run(source, target):
    traffic(source)
    meta, reference, *rows = read(source)
    if not rows or any(
        r["mode"]
        not in ("upstream", "linear2", "linear3", "linear4", "linear6", "linear8")
        for r in rows
    ):
        raise ValueError("expected linear or upstream diagnostic streams")
    path = Path(target)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = Engine(meta["drafter"], meta["chunk"])
    from runtime_mlx.inkling.generate import _unwrap_model

    model = _unwrap_model(engine.rt.model)
    prompt = engine.rt.encode_prompt(REPLAY[2])
    if (
        engine.token != reference["device_key"]
        or digest(prompt) != reference["prompt_hash"]
    ):
        raise ValueError("device settings or prompt changed")
    ref = reference["ids"]
    order = np.asarray(model.lm_head.order_mx).reshape(-1)
    scores = serial_scores(engine, model, prompt, ref, order)
    with path.open("x") as out:
        write(
            out,
            dict(
                setup=meta,
                reference_hash=digest(ref),
                tokens=len(ref),
                prompt_hash=digest(prompt),
                scores_hash=digest(scores),
                vocabulary=len(order),
            ),
        )
        for row in rows:
            for families in ((), FULL, (*FULL, "attention")):
                result = check_stream(
                    engine, model, prompt, ref, order, scores, row, families
                )
                write(out, result)
                print(
                    row["mode"],
                    families or "native",
                    result["first_difference"],
                    result["unequal_rows"],
                    result["issues"],
                    flush=True,
                )
                engine.mx.clear_cache()


def suite_run(
    target,
    tokens=256,
    modes=("linear4", "upstream"),
    drafter="default",
    chunk=32,
    sets=None,
    context=0,
    limit=3,
):
    """Verify ordinary engine calls and replay the actual committed score rows.

    Builds serial references in the same process, so no routing capture is needed.
    The file holds hashes and counts only."""
    from .prompts import prompt_ids, suite
    from .exact import METHODS

    path = Path(target)
    if path.exists():
        raise FileExistsError(path)
    allowed = {"linear4", "upstream"} | {"exact-" + m for m in METHODS}
    if tokens < 2 or not modes or set(modes) - allowed or len(set(modes)) != len(modes):
        raise ValueError("use distinct development decoders and at least two tokens")
    if not 1 <= limit <= len(suite("dev")) or context < 0:
        raise ValueError("invalid development limit or context")
    if sets and any(m.startswith("exact-") for m in modes):
        raise ValueError(
            "the exact verifier cannot be combined with diagnostic substitutions"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = Engine(drafter, chunk)
    from runtime_mlx.inkling.generate import _unwrap_model

    model = _unwrap_model(engine.rt.model)
    order = np.asarray(model.lm_head.order_mx).reshape(-1)
    with path.open("x") as out:
        write(
            out,
            dict(
                setup=dict(
                    stage="load",
                    diagnostic=True,
                    machine=engine.machine,
                    drafter=drafter,
                    chunk=chunk,
                    device_key=engine.token,
                ),
                suite="dev",
                tokens=tokens,
                modes=list(modes),
                vocabulary=len(order),
                requested_context=context,
                limit=limit,
            ),
        )
        for pid, category, text in suite("dev")[:limit]:
            prompt = prompt_ids(engine.rt, text, context)
            serial = engine.run(text, "serial", context, tokens)
            if serial["prompt_hash"] != digest(prompt):
                raise RuntimeError("prompt construction changed")
            ref = serial["ids"]
            scores = serial_scores(engine, model, prompt, ref, order)
            label = dict(prompt_id=pid, category=category, prompt_hash=digest(prompt))
            write(
                out,
                dict(
                    kind="reference",
                    **label,
                    context=len(prompt),
                    reference_hash=digest(ref),
                    tokens=len(ref),
                    scores_hash=digest(scores),
                    **condition(serial),
                ),
            )
            print(pid, "reference", len(prompt), len(ref), flush=True)
            for mode in modes:
                integrated = mode.startswith("exact-")
                target_model = _unwrap_model(engine.target(mode))
                native = engine.run(text, mode, context, tokens)
                row = dict(mode=mode, max_tokens=tokens, ids=native["ids"])
                conditions = sets or (
                    (),
                    FULL,
                    (*FULL, "attention"),
                    INVARIANT,
                    ALL_INVARIANT,
                )
                for families in ((),) if integrated else conditions:
                    result = check_stream(
                        engine, target_model, prompt, ref, order, scores, row, families
                    )
                    if integrated:
                        result["ordinary_ids_hash"] = native["ids_hash"]
                        result["verifier_revision"] = native["verifier_revision"]
                    result.update(kind="stream", **label)
                    write(out, result)
                    print(
                        pid,
                        mode,
                        "engine" if integrated else families or "native",
                        result["first_difference"],
                        result["unequal_rows"],
                        result["score_rows_compared"],
                        result["issues"],
                        flush=True,
                    )
                    engine.mx.clear_cache()
