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


def expected_calls(families, blocks):
    """One intercepted call per block for the head, two stages per visit for dense."""
    per = {"head": 1, "invariant_head": 1, "invariant_dense": 96}
    # The QKV input in every visit, plus the head unless a head control runs it. Expert
    # inputs are rotated inside the fused decode path, one sign set, never 64 rows.
    per["rotation"] = 48 + (0 if {"head", "invariant_head"} & set(families) else 1)
    return Counter({k: blocks * per.get(k, 48) for k in families})


def variants():
    families = ("qkv", "out", "experts")
    return [group for n in range(4) for group in combinations(families, n)]


def attention_paths(width, depths=None, masks=None):
    """Recover the causal KV path in serial order, excluding every sibling."""
    if depths is None and masks is None:
        return [list(range(i + 1)) for i in range(width)]
    if depths is None or masks is None or len(depths) != width or len(masks) != width:
        raise ValueError("missing attention ancestry")
    paths = []
    for i, (depth, mask) in enumerate(zip(depths, masks, strict=True)):
        path = [j for j in range(i + 1) if mask & (1 << j)]
        if (
            not path
            or path[0] != 0
            or path[-1] != i
            or mask >> (i + 1)
            or len(path) != depth + 1
            or (i and (len(path) < 2 or paths[path[-2]] != path[:-1]))
        ):
            raise ValueError("invalid attention ancestry")
        paths.append(path)
    return paths


@contextmanager
def row_control(mx, model, families, *, router_pairs=None, message_pairs=None):
    """Recompute selected verification operations with upstream single-token calls."""
    from runtime_mlx.inkling import model as m

    selected = {}
    for layer in model.layers:
        if "out" in families:
            selected[layer.o_stage] = "out"
        if "qkv" in families:
            selected[layer.qkv_stage] = "qkv"
        if "invariant_dense" in families:
            selected[layer.o_stage] = selected[layer.qkv_stage] = "invariant_dense"
    counts = Counter()
    plain = m.DenseStage.matmul_rotated_f16
    sg = m.DenseStage.matmul_rotated_sg8_f16
    expert = m.PackedMoE._project_fast
    ordered = m.PackedLMHead._ordered_logits
    moe = m.PackedMoE.forward_fast_fused_prerot
    plan = m.sigmoid_top8_norm_and_plan_fast

    attention = m.gqa_relpos_sinks_sdpa_fast
    rotation = m.rht_in_2304_fast

    def rotate(x, signs, n_signs=1, T=None, split_qkv=False, **kw):
        if T is None or T == 1:
            return rotation(x, signs, n_signs=n_signs, T=T, split_qkv=split_qkv, **kw)
        from .invariant import rotate_rows

        counts["rotation"] += 1
        return rotate_rows(x, signs, n_signs=n_signs, T=T, split_qkv=split_qkv, **kw)

    def attend(
        q,
        kv,
        rel,
        rel_proj,
        q_in,
        sinks,
        T,
        length,
        start,
        position,
        capacity,
        sliding,
        **kw,
    ):
        if T == 1:
            return attention(
                q,
                kv,
                rel,
                rel_proj,
                q_in,
                sinks,
                T,
                length,
                start,
                position,
                capacity,
                sliding,
                **kw,
            )
        if (
            kv is None
            or start != 0
            or length != position + T
            or length > 1024
            or kv.dtype != mx.float16
            or kv.shape != (2, 8, capacity, 128)
            or kw.get("kv_fp8")
            or kw.get("kv_q4_scales") is not None
            or kw.get("kv_lm_spec") is not None
        ):
            raise ValueError("attention replay needs contiguous short FP16 history")
        counts["attention"] += 1
        depths, masks = kw.get("tree_depth"), kw.get("tree_mask")
        paths = attention_paths(
            T,
            depths.tolist() if depths is not None else None,
            masks.tolist() if masks is not None else None,
        )
        result = []
        for i, path in enumerate(paths):
            active = position + len(path)
            buffer, cap = kv, capacity
            if path != list(range(i + 1)):
                gather = mx.array([position + j for j in path], dtype=mx.int32)
                buffer = mx.concatenate(
                    [kv[:, :, :position, :], mx.take(kv, gather, axis=2)], axis=2
                )
                cap = active
            result.append(
                attention(
                    q.reshape(T, -1)[i : i + 1],
                    buffer,
                    rel.reshape(T, -1)[i : i + 1],
                    rel_proj,
                    q_in.reshape(T, -1)[i : i + 1],
                    sinks,
                    1,
                    active,
                    0,
                    active - 1,
                    cap,
                    sliding,
                )
            )
        return mx.concatenate(result)

    def gate(fn):
        def tokenwise(h, messages, *weights):
            t = h.shape[-2]
            if t == 1:
                return fn(h, messages, *weights)
            counts["messages"] += 1
            out = mx.concatenate(
                [
                    fn(
                        mx.contiguous(h[..., i : i + 1, :]),
                        mx.contiguous(messages[..., i : i + 1, :]),
                        *weights,
                    )
                    for i in range(t)
                ],
                axis=-2,
            )
            if message_pairs is not None:
                message_pairs.append(
                    (
                        fn(h, messages, *weights).astype(mx.float32),
                        out.astype(mx.float32),
                    )
                )
            return out

        return tokenwise

    def routed(layer, h, *args, **kwargs):
        t = h.shape[0]
        if t == 1:
            return moe(layer, h, *args, **kwargs)

        # Keep the original top-eight and planner kernels. Feed them a projection
        # evaluated one row at a time on the very same activations.
        def substitute(logits, *a, **kw):
            if "invariant_router" in families:
                # Batched matrix-vector products. Not row-invariant in MLX 0.32.5:
                # they differ from one-row products. Kept to document the failure.
                counts["invariant_router"] += 1
                serial = (h[:, None, :] @ layer.router_w_f16.T).reshape(t, -1)
            else:
                counts["router"] += 1
                serial = mx.concatenate(
                    [
                        mx.contiguous(h[i : i + 1]) @ layer.router_w_f16.T
                        for i in range(t)
                    ]
                )
            out = plan(serial, *a, **kw)
            if router_pairs is not None:
                native = plan(logits, *a, **kw)
                router_pairs.append(((logits, *native[:2]), (serial, *out[:2])))
            return out

        with patch.object(m, "sigmoid_top8_norm_and_plan_fast", substitute):
            return moe(layer, h, *args, **kwargs)

    def head(layer, x):
        if layer is not model.lm_head or x.shape[0] == 1:
            return ordered(layer, x)
        if "invariant_head" in families:
            from .invariant import head_rows

            counts["invariant_head"] += 1
            return head_rows(layer, x)
        counts["head"] += 1
        return mx.concatenate(
            [ordered(layer, mx.contiguous(x[i : i + 1])) for i in range(x.shape[0])],
            axis=0,
        )

    def rows(stage, x, n):
        counts[selected[stage]] += 1
        if selected[stage] == "invariant_dense":
            from .invariant import dense_rows

            return dense_rows(stage, mx.contiguous(x[:, :n, :]), n)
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
        if eids.size == 8:
            return expert(
                layer,
                raw,
                rotated,
                eids,
                sorted_cache,
                gu_plan,
                dn_plan,
                dynamic,
                evolved_plan,
            )
        if dynamic or eids.size % 8 or eids.size > 256:
            raise ValueError("expected a fixed top-eight block with at most 32 rows")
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

    def invariant_experts(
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
        if eids.size == 8:
            return expert(
                layer,
                raw,
                rotated,
                eids,
                sorted_cache,
                gu_plan,
                dn_plan,
                dynamic,
                evolved_plan,
            )
        if dynamic or eids.size % 8 or eids.size > 256:
            raise ValueError("expected a fixed top-eight block with at most 32 rows")
        from .invariant import grouped_side, project

        if "grouped_experts" in families:
            counts["grouped_experts"] += 1
            return project(layer, raw, rotated, eids, side_fn=grouped_side)
        counts["invariant_experts"] += 1
        return project(layer, raw, rotated, eids)

    for pair in (
        ("experts", "invariant_experts"),
        ("experts", "grouped_experts"),
        ("invariant_experts", "grouped_experts"),
        ("head", "invariant_head"),
        ("router", "invariant_router"),
        ("qkv", "invariant_dense"),
        ("out", "invariant_dense"),
    ):
        if set(pair) <= set(families):
            raise ValueError("choose one control per operation")
    with ExitStack() as stack:
        if "attention" in families:
            stack.enter_context(patch.object(m, "gqa_relpos_sinks_sdpa_fast", attend))
        if "rotation" in families:
            stack.enter_context(patch.object(m, "rht_in_2304_fast", rotate))
        if "messages" in families:
            for name in (
                "_msg_3x_shared_h_compiled",
                "_msg_3x_split_h_compiled",
                "_msg_1x_compiled",
            ):
                stack.enter_context(patch.object(m, name, gate(getattr(m, name))))
        if selected:
            stack.enter_context(patch.object(m.DenseStage, "matmul_rotated_f16", dense))
            stack.enter_context(
                patch.object(m.DenseStage, "matmul_rotated_sg8_f16", transposed)
            )
        if "experts" in families:
            stack.enter_context(patch.object(m.PackedMoE, "_project_fast", experts))
        if {"invariant_experts", "grouped_experts"} & set(families):
            stack.enter_context(
                patch.object(m.PackedMoE, "_project_fast", invariant_experts)
            )
        if {"head", "invariant_head"} & set(families):
            stack.enter_context(patch.object(m.PackedLMHead, "_ordered_logits", head))
        if {"router", "invariant_router"} & set(families):
            stack.enter_context(
                patch.object(m.PackedMoE, "forward_fast_fused_prerot", routed)
            )
        yield counts


def router_deltas(pairs, n):
    """Report only changed rows, with zero-based indices in execution order."""
    result = []
    if len(pairs) != 48:
        raise ValueError("incomplete router capture")
    for visit, pair in enumerate(pairs):
        blocks = [[np.asarray(x).reshape(n, -1) for x in side] for side in pair]
        for row in range(n):
            changes = {
                key: delta(a[row], b[row])
                for key, a, b in zip(
                    ("scores", "expert_ids", "weights"), *blocks, strict=True
                )
            }
            if any(d["changed"] for d in changes.values()):
                result.append(dict(visit=visit, row=row, **changes))
    return result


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
    groups = variants()
    extra = [
        (*groups[-1], *v)
        for v in (
            ("head",),
            ("router",),
            ("router", "head"),
            ("messages", "head"),
            ("router", "messages", "head"),
        )
    ]
    for names in [*groups, *extra]:
        cache = base.clone()
        cache.begin_spec_verify()
        router_pairs = [] if names == extra[-1] else None
        message_pairs = [] if names == extra[-1] else None
        with row_control(
            mx, model, names, router_pairs=router_pairs, message_pairs=message_pairs
        ) as calls:
            logits, cache, taps = model.forward_all_ordered_logits(
                mx.array(ids, dtype=mx.int32), cache=cache, tap_visits=visits
            )
            mx.eval(logits, taps)
        expected_calls = Counter({name: 1 if name == "head" else 48 for name in names})
        if calls != expected_calls:
            raise RuntimeError(f"expected {expected_calls}, observed {calls}")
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
        if router_pairs is not None:
            results["+".join(names)]["router_changed_rows"] = router_deltas(
                router_pairs, n
            )
            changes = []
            for index, (a, b) in enumerate(message_pairs):
                diff = delta(a, b)
                if diff["changed"]:
                    changes.append(
                        dict(
                            visit=18 + index // 2,
                            gate="mlp" if index % 2 else "qkv",
                            **diff,
                        )
                    )
            results["+".join(names)]["message_changes"] = changes
    factorial = {"+".join(names) or "native" for names in groups}
    return (
        {k: v for k, v in results.items() if k in factorial},
        {k: v for k, v in results.items() if k not in factorial},
    )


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
        results, controls = probe(engine, model, base, ref[:n], ref[1 : n + 1])
        passes.append(
            {"mode": mode, "width": n, "variants": results, "controls": controls}
        )
        print(
            mode,
            {
                k: (
                    v["first_changed_tap"],
                    v["states"]["kv"]["changed"],
                    v["raw_logits"]["changed"],
                )
                for k, v in {**results, **controls}.items()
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
