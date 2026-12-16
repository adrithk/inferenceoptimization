"""Factorial numerical controls for fully accepted blocks. No changes to normal decoding."""

import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import host
from .bench import read
from .cache_probe import cache_delta, delta
from .divergence import serial_history
from .engine import Engine, digest
from .results import traffic
from .study import REPLAY


def variants():
    families = ("qkv", "out", "experts")
    return [group for n in range(4) for group in combinations(families, n)]


@contextmanager
def row_control(mx, model, families):
    """Recompute selected verification operations with upstream single-token calls."""
    from runtime_mlx.inkling import model as m

    selected = {}
    for layer in model.layers:
        if "out" in families:
            selected[layer.o_stage] = "out"
        if "qkv" in families:
            selected[layer.qkv_stage] = "qkv"
    counts = Counter()
    plain = m.DenseStage.matmul_rotated_f16
    sg = m.DenseStage.matmul_rotated_sg8_f16
    expert = m.PackedMoE._project_fast

    def rows(stage, x, n):
        counts[selected[stage]] += 1
        parts = [plain(stage, mx.contiguous(x[:, i : i + 1, :]), 1) for i in range(n)]
        return mx.concatenate(parts, axis=0)

    def dense(stage, x, T, W_cached=None):
        if stage not in selected or T == 1:
            return plain(stage, x, T, W_cached=W_cached)
        if W_cached is not None:
            raise ValueError("unsupported pre-expanded projection")
        return rows(stage, x.reshape(stage.n_mats, T, stage.n), T)

    def transposed(stage, x, T=8, **kw):
        if stage not in selected:
            return sg(stage, x, T=T, **kw)
        # Eight-column tiles. Only the first T columns are active.
        if x.shape != (stage.n_mats, stage.n, 8) or T > 8:
            raise ValueError("unexpected packed SG8 activation")
        return rows(stage, x.transpose(0, 2, 1), T)

    def experts(
        layer,
        raw,
        rotated,
        eids,
        sorted_cache,
        gu_plan=None,
        dn_plan=None,
        dynamic=False,
        evolved_plan=None,
    ):
        if dynamic or eids.size % 8 or eids.size > 64:
            raise ValueError("expected a fixed top-eight linear block")
        counts["experts"] += 1
        parts = []
        for i in range(eids.size // 8):
            ids = eids[8 * i : 8 * (i + 1)]
            plan = m.plan_unified_moe_evolved(ids) if m._has_mpp() else None
            parts.append(
                expert(
                    layer,
                    raw[i : i + 1],
                    rotated[i : i + 1],
                    ids,
                    None,
                    evolved_plan=plan,
                )
            )
        return mx.concatenate(parts, axis=0)

    with ExitStack() as stack:
        if selected:
            stack.enter_context(patch.object(m.DenseStage, "matmul_rotated_f16", dense))
            stack.enter_context(
                patch.object(m.DenseStage, "matmul_rotated_sg8_f16", transposed)
            )
        if "experts" in families:
            stack.enter_context(patch.object(m.PackedMoE, "_project_fast", experts))
        yield counts


def probe(engine, model, base, ids, expected):
    mx = engine.mx
    visits = tuple(range(49))
    indices = np.asarray(model.lm_head.order_mx).reshape(-1)
    n = len(ids)
    state = base.clone()
    activations = []
    scores = []
    for token in ids:
        logits, state, taps = model.forward_ordered_logits(
            [token], cache=state, tap_visits=visits
        )
        mx.eval(logits, taps)
        activations.append(np.asarray(taps))
        scores.append(np.asarray(logits[0]))
    serial_h = np.concatenate(activations, axis=0)
    serial_scores = np.concatenate(scores, axis=0)
    if indices[serial_scores.argmax(axis=1)].tolist() != expected:
        raise RuntimeError("ordered serial replay changed a decision")
    results = {}
    for names in variants():
        cache = base.clone()
        cache.begin_spec_verify()
        with row_control(mx, model, names) as calls:
            logits, cache, taps = model.forward_all_ordered_logits(
                mx.array(ids, dtype=mx.int32), cache=cache, tap_visits=visits
            )
            mx.eval(logits, taps)
        if calls != Counter({name: 48 for name in names}):
            raise RuntimeError(f"expected 48 visits of {names}, observed {calls}")
        cache.commit_spec_verify(n, n)
        current = np.asarray(taps)
        if current.shape != serial_h.shape:
            raise ValueError("unexpected tap shape")
        changes = np.count_nonzero(current != serial_h, axis=(0, 2))
        different = np.flatnonzero(changes)
        actual = np.asarray(logits[0])
        results["+".join(names) or "native"] = {
            "visits": calls,
            "first_changed_tap": int(different[0]) if len(different) else None,
            "different_values_by_tap": changes.tolist(),
            "states": cache_delta(state, cache),
            "raw_logits": delta(actual, serial_scores),
            "hidden": delta(current, serial_h),
            "greedy_matches": indices[actual.argmax(axis=1)].tolist() == expected,
        }
    return results


def run(source, target):
    traffic(source)
    meta, reference, *rows = read(source)
    selected = {}
    for row in rows:
        block = row["traffic"][0]
        n = block["positions"]
        if (
            2 <= n <= 8
            and n == block["commits"]
            and row["ids"][: n + 1] == reference["ids"][: n + 1]
            and (not row["rounds"] or row["rounds"][0]["kind"] == "linear")
        ):
            selected[n] = row["mode"]
    if not selected:
        raise ValueError("need a fully accepted linear first block with matching IDs")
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
    base = serial_history(model, prompt, engine.chunk, ref, 1)
    passes = []
    for n, mode in sorted(selected.items()):
        if host.thermal() in ("serious", "critical"):
            raise RuntimeError("thermal stop")
        results = probe(engine, model, base, ref[:n], ref[1 : n + 1])
        passes.append({"mode": mode, "width": n, "variants": results})
        print(
            mode,
            {
                k: (v["first_changed_tap"], v["states"]["kv"]["changed"])
                for k, v in results.items()
            },
            flush=True,
        )
        engine.mx.synchronize()
        engine.mx.clear_cache()
    with path.open("x") as f:
        json.dump(
            {"setup": meta, "reference_hash": reference["ids_hash"], "passes": passes},
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
