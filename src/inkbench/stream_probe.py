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
from .projection_probe import row_control
from .results import condition, traffic
from .study import REPLAY

FULL = ("qkv", "out", "experts", "router", "messages", "head")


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


def check_stream(engine, model, prompt, ref, order, scores, row, families):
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
        if output != ref[:1]:
            raise RuntimeError("prefill diverged before the control")
        # Enter after prefill. The drafter and its shortlist never call this target head.
        with (
            row_control(engine.mx, model, families) as calls,
            verification_shapes(engine.rt.model) as shapes,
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
    if calls != Counter({k: blocks * (1 if k == "head" else 48) for k in families}):
        raise RuntimeError(f"incomplete row controls {calls}")
    if not families and output != row["ids"]:
        raise RuntimeError("native stream changed since the source capture")
    error = mismatch(ref, output)
    first = error["index"] if error else None
    # Include the first unequal decision. Later scores can be conditioned on different IDs.
    n = min(len(observed), len(scores), first if first is not None else len(scores))
    changed = [i + 1 for i in range(n) if observed[i] != scores[i]]
    return dict(
        diagnostic=True,
        mode=row["mode"],
        controls=families,
        calls=calls,
        tokens=len(output),
        ids_hash=digest(output),
        first_difference=first,
        scores_hash=digest(observed),
        score_rows_compared=n,
        unequal_rows=len(changed),
        first_unequal_row=changed[0] if changed else None,
        rounds=len(rounds),
        widths=Counter(w for w, *_ in rounds),
        trees=sum(tree for _, tree, _, _ in rounds),
        nonprefix_paths=sum(branch for *_, branch in rounds),
        fewer_commits_than_positions=sum(k < w for w, _, k, _ in rounds),
        **condition(
            dict(before=before, after=after, issues=host.issues(before, after))
        ),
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
