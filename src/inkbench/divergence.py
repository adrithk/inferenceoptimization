"""Replay the first differing greedy decision with independent history and batch choices."""

import json
from pathlib import Path
from unittest.mock import patch

from . import host
from .bench import read
from .engine import Engine, digest, routing
from .results import traffic
from .study import REPLAY


def locate(row):
    """Return the number of tokens already yielded and the index in the next yield."""
    i = row["first_difference"]
    if i is None or i < 1 or i >= len(row["ids"]) or row["emitted"][0] != 1:
        raise ValueError("expected a differing decode token after prefill")
    start = 1
    for j, count in enumerate(row["emitted"][1:]):
        if start + count > i:
            return start, i - start, j
        start += count
    raise ValueError("mismatch outside the recorded stream")


def accepted_nodes(draft, parents, path):
    """Locate the anchor and each accepted ancestor through the contested prediction."""
    if (
        not path
        or draft[0] != path[0]
        or len(parents) != len(draft)
        or parents[0] != -1
    ):
        raise ValueError("invalid anchor or tree")
    if any(not 0 <= p < i for i, p in enumerate(parents) if i):
        raise ValueError("invalid parent")
    nodes = [0]
    for token in path[1:]:
        matches = [
            i for i, t in enumerate(draft) if parents[i] == nodes[-1] and t == token
        ]
        if len(matches) != 1:
            raise ValueError("accepted path is missing or ambiguous")
        nodes.append(matches[0])
    return nodes


def capture(engine, model, prompt, row, start, round_index):
    """Clone the live state before upstream begins verification. Check every emitted chunk."""
    from runtime_mlx.inkling.model import Inkling2Cache

    wanted = len(prompt) + start - 1
    found = {}
    begin = Inkling2Cache.begin_spec_verify
    forward = model.forward_all_argmax
    single = model.forward_argmax

    def snapshot(cache):
        if cache.seq_len == wanted:
            found["cache"] = cache.clone()
        return begin(cache)

    def block(ids, cache, **kw):
        if cache.seq_len == wanted:
            found["draft"] = ids.reshape(-1).tolist()
            found["tree"] = kw.get("tree_spec")
        return forward(ids, cache=cache, **kw)

    def one(ids, cache, **kw):
        if cache.seq_len == wanted:
            draft = list(ids) if isinstance(ids, list) else ids.reshape(-1).tolist()
            found.update(cache=cache.clone(), draft=draft, tree=None)
        return single(ids, cache=cache, **kw)

    with (
        patch.object(Inkling2Cache, "begin_spec_verify", snapshot),
        patch.object(model, "forward_all_argmax", block),
        patch.object(model, "forward_argmax", one),
    ):
        it = engine.stream(prompt, row["max_tokens"], row["mode"])
        pos = 0
        try:
            for size in row["emitted"][: round_index + 2]:
                if next(it) != row["ids"][pos : pos + size]:
                    raise RuntimeError(
                        "natural replay changed before or at the mismatch"
                    )
                pos += size
        finally:
            it.close()
    if "cache" not in found or "draft" not in found:
        raise RuntimeError("target did not enter the expected verification call")
    if len(found["draft"]) != row["traffic"][round_index]["positions"]:
        raise RuntimeError("verifier width changed during replay")
    return found


def serial_history(model, prompt, chunk, reference, start):
    from runtime_mlx.inkling.generate import _prefill_prompt

    preds, cache, *_ = _prefill_prompt(
        model, prompt, ordered=False, prefill_chunk=chunk, prompt_cache=None
    )
    if int(preds[0, -1]) != reference[0]:
        raise RuntimeError("serial prefill changed")
    for i in range(1, start):
        preds, cache = model.forward_argmax([reference[i - 1]], cache=cache)
        if int(preds[0, -1]) != reference[i]:
            raise RuntimeError(f"serial history changed at index {i}")
    return cache


def evaluate(mx, model, history, draft, tree, nodes, batched):
    """Teacher-force the shared path. Keep all proposals in the batched case."""
    import numpy as np

    cache = history.clone()
    visits = tuple(range(49))
    routes = []
    if batched:
        inputs = mx.array(draft, dtype=mx.int32)
        cache.begin_spec_verify()
        with routing(routes):
            scores, _, taps = model.forward_all_ordered_logits(
                inputs, cache=cache, tap_visits=visits, tree_spec=tree
            )
        chosen = nodes[-1]
        indices = nodes
    else:
        prior = []
        for i in nodes[:-1]:
            pred, cache = model.forward_argmax([draft[i]], cache=cache)
            prior.append(int(pred[0, -1]))
        with routing(routes):
            scores, _, taps = model.forward_ordered_logits(
                [draft[nodes[-1]]], cache=cache, tap_visits=visits
            )
        chosen = 0
        indices = [0]
    if len(routes) != 48:
        raise RuntimeError("incomplete layer capture")
    mx.eval(scores, taps, *routes)
    raw = np.asarray(scores[0].astype(mx.float32))
    order = np.asarray(model.lm_head.order_mx).reshape(-1)
    winners = [int(order[raw[i].argmax()]) for i in indices]
    if not batched:
        winners = prior + winners
    final = taps[chosen, -1].reshape(1, 1, -1)
    one_head = model.lm_head.ordered_logits(final)
    return dict(
        predictions=winners,
        logits=raw[chosen].copy(),
        hidden=np.array(taps[chosen].astype(mx.float32)),
        routes=np.stack([np.asarray(a).reshape(-1, 8)[chosen] for a in routes]),
        single_head=np.asarray(one_head[0, 0].astype(mx.float32)).copy(),
    )


def compare(condition, base, order, cap, serial, other, expected):
    import numpy as np

    def winner(token):
        return (
            "serial"
            if token == serial
            else "speculative"
            if token == other
            else "other"
        )

    def margin(scores):
        vals = scores if not cap else cap * np.tanh(scores / cap)
        return float(vals[order == serial][0] - vals[order == other][0])

    hidden_diff = condition["hidden"] - base["hidden"]
    drift = np.sqrt(np.mean(hidden_diff**2, axis=1))
    changed = np.flatnonzero(drift)
    route = np.sort(condition["routes"], axis=1)
    original = np.sort(base["routes"], axis=1)
    flipped = np.flatnonzero(np.any(route != original, axis=1))
    return dict(
        winner=winner(condition["predictions"][-1]),
        earlier_decisions_match=condition["predictions"][:-1] == expected,
        serial_minus_speculative=margin(condition["logits"]),
        single_head_winner=winner(int(order[condition["single_head"].argmax()])),
        single_head_margin=margin(condition["single_head"]),
        first_changed_tap=int(changed[0]) if len(changed) else None,
        changed_expert_visits=flipped.tolist(),
        hidden_rms_difference=drift.tolist(),
    )


def probe(engine, prompt, ref, row):
    import numpy as np
    from runtime_mlx.inkling.generate import _unwrap_model
    from .cache_probe import cache_delta, early, hybrid

    start, offset, j = locate(row)
    i = start + offset
    if i >= len(ref["ids"]):
        raise ValueError("length differences require a separate EOS investigation")
    model = _unwrap_model(engine.rt.model)
    origin = early(engine, model, prompt, ref, row, capture, serial_history)
    snapshot = capture(engine, model, prompt, row, start, j)
    draft, tree = snapshot["draft"], snapshot["tree"]
    parents = tree["parents"] if tree is not None else list(range(-1, len(draft) - 1))
    nodes = accepted_nodes(draft, parents, ref["ids"][start - 1 : i])
    serial = serial_history(model, prompt, engine.chunk, ref["ids"], start)
    if serial.seq_len != snapshot["cache"].seq_len:
        raise RuntimeError("cache lengths differ")
    order = np.asarray(model.lm_head.order_mx).reshape(-1)
    choices = (ref["ids"][i], row["ids"][i])
    expected = ref["ids"][start:i]
    result = {}
    base = None
    for history, cache in (("serial", serial), ("speculative", snapshot["cache"])):
        for batched in (False, True):
            sample = evaluate(engine.mx, model, cache, draft, tree, nodes, batched)
            if base is None:
                base = sample
            key = history + ("_block" if batched else "_step")
            result[key] = compare(
                sample, base, order, model.lm_head.cap, *choices, expected
            )
            if batched and len(draft) > len(nodes):
                # Same shape and ancestry, different values outside the causal path.
                changed = [
                    t if k in nodes else (t + 1) % 100000 for k, t in enumerate(draft)
                ]
                control = evaluate(engine.mx, model, cache, changed, tree, nodes, True)
                result[key]["off_path_max_logit_delta"] = float(
                    np.max(np.abs(sample["logits"] - control["logits"]))
                )
    for key, side in (("serial_step", "serial"), ("speculative_block", "speculative")):
        if result[key]["winner"] != side or not result[key]["earlier_decisions_match"]:
            raise RuntimeError(f"{key} failed to reproduce the recorded decision")
    mixed = {}
    spec = snapshot["cache"]
    if serial.seq_len <= 1024:
        for name, cache in (
            ("speculative_kv_serial_conv", hybrid(spec, serial)),
            ("serial_kv_speculative_conv", hybrid(serial, spec)),
        ):
            sample = evaluate(engine.mx, model, cache, draft, tree, nodes, True)
            mixed[name] = compare(
                sample, base, order, model.lm_head.cap, *choices, expected
            )
    return dict(
        mode=row["mode"],
        diagnostic=True,
        first_difference=i,
        round_index=j,
        first_index_in_round=start,
        positions=len(draft),
        path=nodes,
        branching=tree is not None,
        output_hash=row["ids_hash"],
        reference_hash=ref["ids_hash"],
        prompt_hash=row["prompt_hash"],
        cells=result,
        origin=origin,
        history_delta=cache_delta(serial, spec) if mixed else None,
        mixed_block=mixed,
    )


def run(source, target):
    # Validate the exported trial identities, reference and traffic ledger before GPU work.
    traffic(source)
    meta, ref, *rows = read(source)
    candidates = [r for r in rows if r["first_difference"] is not None]
    if not candidates:
        raise ValueError("no differing tokens in the supplied routing run")
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    engine = Engine(meta["drafter"], meta["chunk"])
    prompt = engine.rt.encode_prompt(REPLAY[2])
    if engine.token != ref["device_key"] or digest(prompt) != ref["prompt_hash"]:
        raise ValueError("incompatible device, software, settings or prompt")
    passes = []
    for row in candidates:
        if host.thermal() in ("serious", "critical"):
            raise RuntimeError("thermal stop")
        data = probe(engine, prompt, ref, row)
        passes.append(data)
        print(
            row["mode"],
            data["first_difference"],
            {k: v["winner"] for k, v in data["cells"].items()},
            flush=True,
        )
        engine.mx.synchronize()
        engine.mx.clear_cache()
    with target.open("x") as f:
        json.dump(dict(setup=meta, passes=passes), f, indent=2, allow_nan=False)
        f.write("\n")
