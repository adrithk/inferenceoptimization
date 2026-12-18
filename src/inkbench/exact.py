"""Opt-in greedy verification on M5. The packed weights and serial prefill are shared.

Uses the pinned LookAtMyQuant block and expert interfaces (see UPSTREAM-LICENSE).
Only the local verifier has alternate operation bindings. It never changes classes,
global MLX functions, the reference model or acceptance logic.
"""

import os
from copy import copy
from functools import cache
from hashlib import sha256
from pathlib import Path
from types import MethodType

from . import attention, dense as projection, invariant

PREFIX = "exact-"
METHODS = frozenset(
    {"upstream", "nocopy", "copy8", "skip", "m5"} | {f"linear{i}" for i in range(2, 9)}
)


@cache
def revision():
    """Fingerprint local implementation files once, before any trial timers."""
    h = sha256()
    for name in (
        "engine",
        "policy",
        "invariant",
        "exact",
        "attention",
        "dense",
        "shortlist",
        "m5_decode",
    ):
        h.update(name.encode() + b"\0")
        h.update(Path(__file__).with_name(name + ".py").read_bytes())
    return h.hexdigest()


def decoder(mode):
    """Return the proposal method, rejecting unrecognized exact variants."""
    if not mode.startswith(PREFIX):
        return mode
    name = mode[len(PREFIX) :]
    if name not in METHODS:
        raise ValueError(f"unsupported exact proposal method {name!r}")
    return name


def _stage(original, mx):
    stage = copy(original)

    def dense(x, T, W_cached=None):
        if W_cached is not None:
            raise ValueError("exact verification requires packed projections")
        return projection.project(original, x, T)

    def sg8(x, T=8, **kwargs):
        if T > 8:
            raise ValueError("unexpected transposed activation")
        if x.shape == (original.n_mats * T, original.n):
            return dense(x, T)
        if x.shape != (original.n_mats, original.n, 8):
            raise ValueError("unexpected transposed activation")
        return dense(mx.contiguous(x.transpose(0, 2, 1)[:, :T, :]), T)

    stage.matmul_rotated_f16 = dense
    stage.matmul_rotated_sg8_f16 = sg8
    return stage


def matvec(h, weight):
    """Keep M=1 and put token positions in the batch, including for the 3 QKV groups."""
    # MLX can select a different reduction for [T, K] @ [K, N]. Preserve
    # [T, 1, K] @ [1, K, N] without materializing T copies of the weights.
    return (h[..., None, :] @ weight.swapaxes(-1, -2)[..., None, :, :]).squeeze(-2)


def message_gate(mx):
    """Compile the same one-row math for MLP, shared-QKV and separate-QKV inputs."""

    @mx.compile
    def apply(h, messages, dh, dm, fm):
        hn = mx.fast.rms_norm(h, None, 1e-6).astype(mx.bfloat16)
        mn = mx.fast.rms_norm(messages, None, 1e-6).astype(mx.bfloat16)
        return matvec(matvec(hn, dh) + matvec(mn, dm), fm)

    return apply


def _moe(layer, h, x, residual, conv_weight, cache, slot, T, tree_lag=None):
    """Match the T=1 router products and keep the fused top-8 and both work plans."""
    from runtime_mlx.inkling import model as m

    scores = matvec(h, layer.router_w_f16)
    gu, dn = layer.gu_unified, layer.dn_unified
    ids, weights, gate_plan, down_plan = m.sigmoid_top8_norm_and_plan_fast(
        scores,
        layer.router_bias,
        layer.cfg.route_scale,
        gu.exp_fid,
        gu.fids,
        dn.exp_fid,
        dn.fids,
    )
    down = invariant.project(
        layer,
        h,
        x,
        ids,
        invariant.grouped_side,
        plans=(gate_plan, down_plan),
    )
    prev = cache.get_conv_prev(slot, 3, 2304)
    if layer.dn_signs_out is None:
        out, new, raw = m.moe_wsum_sconv4_res_fused(
            down, weights, prev, conv_weight, residual, T, tree_lag=tree_lag
        )
    else:
        raw = layer._sum_fast(down, ids, weights, False).reshape(1, T, 2304)
        out, new = m.short_conv4_res_fused(
            prev,
            raw,
            conv_weight,
            T,
            2304,
            residual=residual,
            tree_lag=tree_lag,
        )
    cache.set_conv_after(slot, 3, prev, raw, new)
    return out


def causal_paths(width, tree):
    """Read CPU ancestry once per block. A linear prefix uses the original KV buffer."""
    if not 2 <= width <= 32:
        raise ValueError("verification must have 2 to 32 positions")
    if tree is None:
        return (None,) * width
    parents = tree["parents"]
    if len(parents) != width or parents[0] != -1:
        raise ValueError("invalid root or tree width")
    paths = [[0]]
    for i, p in enumerate(parents[1:], 1):
        if not 0 <= p < i:
            raise ValueError("invalid parent")
        paths.append([*paths[p], i])
    if paths != tree["paths"]:
        raise ValueError("inconsistent tree ancestry")
    return tuple(None if len(p) == i + 1 else p for i, p in enumerate(paths))


class Verification:
    parallel = False

    def __init__(self, base, mx):
        from runtime_mlx.inkling import model as m

        self.mx = mx
        self.attention = m.gqa_relpos_sinks_sdpa_fast
        self.parallel = os.getenv("LAMQ_FUSED_SDPA", "1").strip() == "1"
        self.paths = ()
        self.native = copy(base)
        self.block = copy(base)
        self.block.layers = []
        def rotate(
            x,
            signs,
            n_signs=1,
            T=None,
            split_qkv=False,
            out_dtype=None,
            transpose_for_sg8=False,
            pad_zero_row=False,
        ):
            # Exact dense projections read contiguous [n_mats * T, 2304] directly;
            # skip upstream's transpose-to-[n_mats, 2304, 8] + copy round-trip at T=5..8.
            return invariant.rotate_rows(
                x,
                signs,
                n_signs=n_signs,
                T=T,
                split_qkv=split_qkv,
                out_dtype=out_dtype,
                transpose_for_sg8=False,
                pad_zero_row=pad_zero_row,
            )

        overrides = dict(
            rht_in_2304_fast=rotate,
            gqa_relpos_sinks_sdpa_fast=self.attend,
        )
        gate = message_gate(mx)
        for name in (
            "_msg_3x_shared_h_compiled",
            "_msg_3x_split_h_compiled",
            "_msg_1x_compiled",
        ):
            overrides[name] = gate
        forward = invariant.bind_operations(
            m.PackedDecoderLayer.forward_fast, **overrides
        )
        for idx, original in enumerate(base.layers):
            layer = copy(original)
            layer.qkv_stage = _stage(original.qkv_stage, mx)
            layer.o_stage = _stage(original.o_stage, mx)
            layer.moe = copy(original.moe)
            layer.moe.forward_fast_fused_prerot = MethodType(_moe, layer.moe)
            if idx == 0:
                def first_layer_forward(self, *args, _fn=forward, _mx=mx, **kwargs):
                    out = _fn(self, *args, **kwargs)
                    _mx.async_eval(out)
                    return out
                layer.forward_fast = MethodType(first_layer_forward, layer)
            else:
                layer.forward_fast = MethodType(forward, layer)
            self.block.layers.append(layer)
        # The prompt path requests only the last logit. The private head also
        # lets a diagnostic observe every chosen row without touching serial.
        head = copy(base.lm_head)
        head._ordered_logits = lambda x: (
            base.lm_head._ordered_logits(x)
            if x.shape[0] == 1
            else invariant.head_rows(head, x)
        )
        self.native.lm_head = self.block.lm_head = head

    def run(self, ids, cache, **kwargs):
        if not kwargs["all_logits"]:
            return self.native._forward_core_fast(ids, cache, **kwargs)
        width = len(ids) if isinstance(ids, (list, tuple)) else int(ids.size)
        if width == 1:
            return self.native._forward_core_fast(ids, cache, **kwargs)
        if self.paths:
            raise RuntimeError("overlapping verification on the same model")
        self.paths = causal_paths(width, kwargs.get("tree_spec"))
        try:
            indices = attention.ancestry(self.paths) if self.parallel else None
            self.table = (
                None
                if indices is None
                else self.mx.array(indices, dtype=self.mx.uint32)
            )
            return self.block._forward_core_fast(ids, cache, **kwargs)
        finally:
            self.table = None
            self.paths = ()

    def attend(
        self,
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
        mx = self.mx
        # Positions are absolute. Storage is relative to the sliding window's
        # first retained key. A newly appended block is still contiguous.
        stored = length - T
        if (
            len(self.paths) != T
            or stored < 0
            or length > capacity
            or start + stored != position
            or kv is None
            or kv.dtype != mx.float16
            or kv.shape != (2, 8, capacity, 128)
            or (not sliding and start != 0)
            or (sliding and stored < min(1024, position))
            or kw.get("kv_fp8")
            or kw.get("kv_q4_scales") is not None
            or kw.get("kv_lm_spec") is not None
        ):
            raise ValueError("unsupported FP16 KV layout")
        if self.parallel:
            splits = attention.partitions(stored + 1, sliding)
            # Across a split threshold, retain the individual dispatch for
            # each query so its reduction tree matches the serial decoder.
            if splits == attention.partitions(length, sliding):
                return attention.attention(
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
                    self.table,
                    splits,
                )
        queries, relative, inputs = (
            q.reshape(T, -1),
            rel.reshape(T, -1),
            q_in.reshape(T, -1),
        )
        result = []
        for i, path in enumerate(self.paths):
            buffer, cap, active = kv, capacity, stored + i + 1
            if path is not None:
                # Sibling keys change the serial reduction order even when masked.
                gather = mx.array([stored + j for j in path], dtype=mx.int32)
                buffer = mx.concatenate(
                    [kv[:, :, :stored, :], mx.take(kv, gather, axis=2)], axis=2
                )
                cap = active = stored + len(path)
            result.append(
                self.attention(
                    queries[i : i + 1],
                    buffer,
                    relative[i : i + 1],
                    rel_proj,
                    inputs[i : i + 1],
                    sinks,
                    1,
                    active,
                    start,
                    start + active - 1,
                    cap,
                    sliding,
                )
            )
        return mx.concatenate(result)


def build(model, mx):
    """Return a separate greedy target with normal prefill and specialized block math."""
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling.generate import _unwrap_model

    base = _unwrap_model(model)
    cfg = base.cfg
    if (
        not base._fast
        or not fk._has_mpp()
        or cfg.global_kv_mode != "fp16"
        or cfg.moe_k_max != 8
        or cfg.moe_ratio_thr > 0
        or cfg.sliding_window_size != 1024
        or base.split is not None
        or len(base.layers) != 24
    ):
        raise ValueError("exact decoding needs the pinned M5 packed FP16-cache model")
    verifier = Verification(base, mx)
    target = copy(verifier.native)
    target._forward_core_fast = verifier.run
    return target
