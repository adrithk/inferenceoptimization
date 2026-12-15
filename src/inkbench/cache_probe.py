"""Independent checks of the earliest committed decoder states, outside all timings."""

import sys
from copy import copy

import numpy as np


def delta(a, b):
    """Compare aligned numeric tensors, ignoring layout, capacity and signed zero."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not a.size:
        raise ValueError("empty or incompatible tensor comparison")
    diff = a.astype(np.float32) - b.astype(np.float32)
    if not np.isfinite(diff).all():
        raise ValueError("nonfinite cache comparison")
    return dict(
        elements=a.size,
        changed=int(np.count_nonzero(diff)),
        max_abs=float(np.max(np.abs(diff))),
    )


def merged(parts):
    return dict(
        elements=sum(p["elements"] for p in parts),
        changed=sum(p["changed"] for p in parts),
        max_abs=max(p["max_abs"] for p in parts),
        first_changed_visit=next(
            (i for i, p in enumerate(parts) if p["changed"]), None
        ),
    )


def same_layout(a, b):
    if (
        a.seq_len != b.seq_len
        or a.kv_len != b.kv_len
        or a.kv_start != b.kv_start
        or a.l18_state is not None
        or b.l18_state is not None
    ):
        raise ValueError(
            "cache states need matching FP16 history and no auxiliary state"
        )


def cache_delta(a, b):
    same_layout(a, b)
    kv, conv = [], []
    for i, n in enumerate(a.kv_len):
        # Only the active prefix is defined. Never compare unused buffer capacity.
        if (
            n != a.seq_len
            or a.kv_start[i] != 0
            or a.kv_f16[i] is None
            or b.kv_f16[i] is None
        ):
            raise ValueError("expected a short, contiguous FP16 history")
        kv.append(delta(a.kv_f16[i][:, :, :n, :], b.kv_f16[i][:, :, :n, :]))
        conv.append(
            merged(
                [
                    delta(x, y)
                    for x, y in zip(a.conv_states[i], b.conv_states[i], strict=True)
                ]
            )
        )
    return dict(kv=merged(kv), conv=merged(conv))


def hybrid(kv, conv):
    """Construct a read-only view. The evaluator must clone it before any forwards."""
    same_layout(kv, conv)
    state = copy(kv)
    state.conv_states = conv.conv_states
    return state


def first_layer(mx, model, base, ids):
    """Read actual intermediates in the pinned upstream layer without changing its math."""
    layer = model.layers[0]
    n = len(ids)
    cache = base.clone()
    if n > 1:
        cache.begin_spec_verify()
    h = model.embed(mx.array(ids, dtype=mx.int32))[0]
    variables = {}
    targets = {
        layer.forward_fast.__code__: "q_in x_rot5 y_qkv q rel_st kv_f16 attn_out o_rot o_out h_post h_mlp_f16 x_rot_gu",
        layer.moe.forward_fast_fused_prerot.__code__: "logits_f16 eids_flat w_norm y_dn raw_sum",
        layer.moe._project_fast.__code__: "gu act_rot",
    }

    def read_layer(frame, event, _result):
        if event == "return" and frame.f_code in targets:
            for key in targets[frame.f_code].split():
                variables[key] = frame.f_locals[key]

    previous = sys.getprofile()
    try:
        sys.setprofile(read_layer)
        out = layer.forward_fast(h, None, 0, cache.seq_len, n, cache, 0)
    finally:
        sys.setprofile(previous)
    mx.eval(h, out, *variables.values())
    selected = dict(embedding=np.asarray(h[0]))
    sequence = (
        "q_in x_rot5 y_qkv q rel_st kv_f16 attn_out o_rot o_out h_post h_mlp_f16 "
        "x_rot_gu logits_f16 eids_flat w_norm gu act_rot y_dn raw_sum"
    )
    for name in sequence.split():
        arr = np.asarray(variables[name])
        if name == "x_rot5":
            # SG8 uses a token-last layout with padding to 8 instead of [sign,token,column].
            x = arr[:, :, 0] if arr.ndim == 3 else arr.reshape(5, n, 2304)[:, 0]
        elif name == "kv_f16":
            x = arr[:, :, 0, :]
        else:
            x = arr.reshape(n, -1)[0]
        selected[name] = x
    selected["out"] = np.asarray(out[0])
    return selected


def rollback(mx, model, snapshot, accepted):
    """Verify that trimming the speculative state preserves the independently sliced prefix."""
    inputs = snapshot["draft"]
    n = len(inputs)
    cache = snapshot["cache"].clone()
    if snapshot["tree"] is not None or not 1 <= accepted < n:
        raise ValueError("expected a partially accepted linear block")
    before = cache.seq_len
    cache.begin_spec_verify()
    _, cache = model.forward_all_argmax(mx.array(inputs, dtype=mx.int32), cache=cache)
    mx.eval(*cache.state)
    expected_kv = []
    expected_conv = []
    for i, states in enumerate(cache._spec_conv_pair):
        expected_kv.append(np.array(cache.kv_f16[i][:, :, : before + accepted, :]))
        histories = []
        for old, new in states:
            history = np.concatenate(
                [np.asarray(old), np.asarray(new)[:, :accepted, :]], axis=1
            )
            histories.append(history[:, -3:, :].copy())
        expected_conv.append(histories)
    cache.commit_spec_verify(accepted, n)
    if cache.seq_len != before + accepted or any(
        x != cache.seq_len for x in cache.kv_len
    ):
        raise RuntimeError("rollback left incorrect cache length")
    kv, conv = [], []
    for i, expected in enumerate(expected_kv):
        kv.append(delta(expected, cache.kv_f16[i][:, :, : cache.seq_len, :]))
        conv.append(
            merged(
                [
                    delta(a, b)
                    for a, b in zip(expected_conv[i], cache.conv_states[i], strict=True)
                ]
            )
        )
    return dict(positions=n, accepted=accepted, kv=merged(kv), conv=merged(conv))


def early(engine, model, prompt, ref, row, capture, serial_history):
    """Use a naturally fully accepted linear first round, then a partial second round."""
    if len(row["traffic"]) < 2:
        return None
    first, second = row["traffic"][:2]
    n = first["positions"]
    if not 2 <= n <= 8 or first["commits"] != n or row["first_difference"] <= n:
        return None
    a = capture(engine, model, prompt, row, 1, 0)
    if a["tree"] is not None or a["draft"] != ref["ids"][:n]:
        return None
    serial = serial_history(model, prompt, engine.chunk, ref["ids"], 1)
    prefill = cache_delta(serial, a["cache"])
    single = first_layer(engine.mx, model, serial, a["draft"][:1])
    block = first_layer(engine.mx, model, serial, a["draft"])
    steps = {k: delta(x, block[k]) for k, x in single.items()}
    b = capture(engine, model, prompt, row, 1 + n, 1)
    for i, token in enumerate(a["draft"]):
        pred, serial = model.forward_argmax([token], cache=serial)
        if int(pred[0, -1]) != ref["ids"][i + 1]:
            raise RuntimeError("serial continuation diverged in the first round")
    committed = cache_delta(serial, b["cache"])
    check = None
    if b["tree"] is None and second["commits"] < second["positions"]:
        check = rollback(engine.mx, model, b, second["commits"])
    return dict(
        positions=n,
        prefill=prefill,
        anchor_first_layer=steps,
        after_full_acceptance=committed,
        rollback=check,
    )
