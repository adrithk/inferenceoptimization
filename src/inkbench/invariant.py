"""Batch-invariant projections for verification blocks.

On the M5 a single decode token computes each of its eight expert slots with a
per-slot kernel (periodic formats on this model) and runs SwiGLU in its three-part
configuration. Blocks of
2-32 tokens switch to a grouped kernel with half-precision partial sums and to a
different SwiGLU tiling. The helpers here launch the single-token kernels once over
every slot of a block, so each slot executes the code it would execute alone, in one
dispatch per kernel. The opt-in exact verifier uses the grouped implementation.
The probe checks bits against one-row calls on real packed layers before timing.
"""

import math
import random
import statistics
import time
from types import FunctionType, SimpleNamespace

from . import host
from .engine import check_assets
from .packed import layer as load_layer

LAYERS = (0, 6, 11, 23)
WIDTHS = (2, 3, 4, 6, 8)
PAIR = 2


def single_token_path(side, x_div):
    """Mirror `UnifiedMoESide.__call__`'s choice for one token's eight slots."""
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling import specevolve_kernels as se

    if (
        not side._periodic
        and fk._has_mpp()
        and side.n_experts == 128
        and se.unified_moe_can_use_evolved(
            side.m_rows, side.n_cols, side.n_rg, x_div, 8
        )
    ):
        return "evolved"
    if side._periodic and side.n_rg == 1:
        return "periodic"
    return "unified"


def direct_side(side, x, eids, x_div, x_raw=None):
    """Run every slot of a block through the kernel one token's slots would use.

    Both supported single-token kernels place slots on the grid's second axis, so a
    wider grid adds threadgroups without changing any slot's arithmetic."""
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling import specevolve_kernels as se

    path = single_token_path(side, x_div)
    ns = int(eids.size)
    ids = (eids if eids.dtype == mx.uint32 else eids.astype(mx.uint32)).reshape(-1)
    base = [
        x.reshape(-1),
        side.codes,
        side.scales,
        side._kern_fid,
        side.exp_code_off,
        side.exp_scale_off,
    ]
    if path == "periodic":
        sg, rps, lpr = (4 if side.n_cols == 2048 else 8), 4, 16
        ntg = fk._moe_row_blocks(side.m_rows, side.n_cols, sg, rps, lpr)
        kernel = fk._make_periodic_moe_t1_kernel(side.n_cols, side.fids, rps, sg, lpr)
        tail = (
            [(x if x_raw is None else x_raw).reshape(-1), *side._nv_args]
            if side.has_nvfp4
            else []
        )
        return kernel(
            inputs=[
                *base,
                *side._lut_args,
                ids,
                fk._u32(side.m_rows, ns, x_div, ntg),
                *tail,
            ],
            grid=(ntg * sg * 32, ns, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(ns, side.m_rows)],
            output_dtypes=[mx.float32],
        )[0]
    if path != "evolved":
        raise ValueError("unsupported single-token expert path")
    fs = tuple(side.fids)
    args = list(base)
    args.extend(side.fast_luts[se._MOE_GROUP[f]].reshape(-1) for f in fs if f < 7)
    go = gout = False
    if 7 in fs:
        nv, off, outer, e2, e4 = side._nv_tuple
        go = side.n_rg > 1 and off.size == 128 * side.n_rg
        gout = side.n_rg > 1 and outer.size == 128 * side.n_rg
        raw = x if x_raw is None else x_raw
        args.extend([raw.reshape(-1), nv, off, outer, e2, e4])
    args.append(ids)
    kernel, nt, mt = se._moe_kernel(
        side.n_cols, side.m_rows, x_div, side.n_rg, fs, 1, go, gout
    )
    return kernel(
        inputs=args,
        grid=(side.m_rows // mt * nt, ns, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(ns, side.m_rows)],
        output_dtypes=[mx.float32],
    )[0]


def _pp7_exact(n, lpr, rps, c_val):
    """NVFP4 work unit for `c_val` slots with the single-token FP32 dot products.

    Upstream's grouped NVFP4 helper multiplies in half4 before converting. The
    one-token helper widens to float4 and uses `dot`. This keeps one accumulator per
    slot with the one-token expression, lane mapping and shuffle order."""
    inner = (rps // 2) if (c_val >= 3 and rps >= 4) else rps
    passes = rps // inner
    iters, wpr, spr = n // (lpr * 16), n // 8, n // 16
    out = [
        f"inline void umoe_pp7_c{c_val}("
        "const device half* x_raw, const device uint* ecodes, const device uchar* env_scales, float eouter, "
        "const threadgroup half2* tg_e2m1p, const threadgroup half* tg_e4m3, "
        "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint packed, uint hl) {"
    ]
    a = out.append
    for b in range(c_val):
        a(f"    const uint s{b} = (packed >> {b * 8}u) & 0xFFu;")
        a(f"    const device half* xp{b} = x_raw + (ulong)((x_div == 1u) ? s{b} : (s{b} / x_div)) * {n}u;")
    a(f"    for (uint pp = 0; pp < {passes}u; pp++) {{ const uint rb0 = r0 + pp * {inner}u;")
    for b in range(c_val):
        a(f"        float acc{b}[{inner}]; for (uint r = 0; r < {inner}u; r++) acc{b}[r] = 0.0f;")
    a(f"        for (uint it = 0; it < {iters}u; it++) {{")
    a(f"            const uint c = hl + {lpr}u * it, col0 = c * 16u;")
    for b in range(c_val):
        a(f"            float4 x{b}[4];")
        for q in range(4):
            a(f"            x{b}[{q}] = float4(*(const device half4*)(xp{b} + col0 + {q * 4}u));")
    a(f"            #pragma unroll\n            for (uint r = 0; r < {inner}u; r++) {{")
    a("                const uint row = min(rb0 + r, m_rows - 1u);")
    a(f"                const uint2 ab = *(const device uint2*)(ecodes + (ulong)row * {wpr}u + 2u * c);")
    a(f"                const float bsc = (float)tg_e4m3[env_scales[(ulong)row * {spr}u + c]];")
    a("                const float4 wv0 = float4(float2(tg_e2m1p[ab.x & 255u]), float2(tg_e2m1p[(ab.x >> 8u) & 255u]));")
    a("                const float4 wv1 = float4(float2(tg_e2m1p[(ab.x >> 16u) & 255u]), float2(tg_e2m1p[ab.x >> 24u]));")
    a("                const float4 wv2 = float4(float2(tg_e2m1p[ab.y & 255u]), float2(tg_e2m1p[(ab.y >> 8u) & 255u]));")
    a("                const float4 wv3 = float4(float2(tg_e2m1p[(ab.y >> 16u) & 255u]), float2(tg_e2m1p[ab.y >> 24u]));")
    for b in range(c_val):
        a(
            f"                acc{b}[r] += (dot(wv0, x{b}[0]) + dot(wv1, x{b}[1]) + dot(wv2, x{b}[2]) + dot(wv3, x{b}[3])) * bsc;"
        )
    a("            }")
    a("        }")
    a(f"        #pragma unroll\n        for (uint r = 0; r < {inner}u; r++) {{")
    for b in range(c_val):
        a(f"            float sv{b} = acc{b}[r];")
        st = lpr // 2
        while st >= 1:
            a(f"            sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
            st //= 2
        a(f"            if (hl == 0u && rb0 + r < m_rows) y[(ulong)s{b} * y_stride + rb0 + r] = sv{b} * eouter;")
    a("        }")
    a("    }")
    a("}")
    return "\n".join(out)


_GROUPED = {}


def bind_operations(fn, **replacements):
    """Reuse a pinned Python function with private bindings for selected operations."""
    if not replacements.keys() <= set(fn.__code__.co_names):
        raise RuntimeError("pinned operation bindings changed")
    clone = FunctionType(
        fn.__code__, {**fn.__globals__, **replacements}, fn.__name__,
        fn.__defaults__, fn.__closure__,
    )
    clone.__kwdefaults__ = fn.__kwdefaults__
    return clone


def grouped_kernel(n, fids, rps, sg, lpr):
    """Upstream's grouped periodic MoE kernel with the NVFP4 helper made row-exact.

    The other formats already share their decode helper with the one-token kernel.
    The upstream source is captured, the NVFP4 helpers are replaced, and the kernel
    is renamed so it never collides with the cached original."""
    key = (n, fids, rps, sg, lpr)
    if key in _GROUPED:
        return _GROUPED[key]
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    # Capture only this invocation of the source builder. Never replace MLX's
    # process-wide compiler, even briefly, when another kernel could be created.
    capture = SimpleNamespace(fast=SimpleNamespace(metal_kernel=lambda **kw: kw))
    build = bind_operations(fk._make_unified_moe_kernel.__wrapped__, mx=capture)
    seen = build(
        n, fids, "grouped", rps=rps, sg=sg, lpr=lpr, n_rg=1, stage_rtr=False, per_expert=True
    )
    header = seen["header"]
    if 7 in fids:
        if "half2(lut_e2m1[idx & 15u], lut_e2m1[idx >> 4u])" not in seen["source"]:
            raise RuntimeError("NVFP4 nibble order changed")
        for c_val in (1, 2, 3, 4):
            start = header.index(f"inline void umoe_pp7_c{c_val}(")
            end = header.find("inline void ", start + 1)
            end = len(header) if end < 0 else end
            body = _pp7_exact(n, math.gcd(n // 16, lpr), rps, c_val)
            header = header[:start] + body + ("\n" if end < len(header) else "") + header[end:]
    _GROUPED[key] = mx.fast.metal_kernel(
        name=seen["name"] + "_rowexact",
        input_names=seen["input_names"],
        output_names=seen["output_names"],
        header=header,
        source=seen["source"],
    )
    return _GROUPED[key]


def grouped_side(side, x, eids, x_div, x_raw=None, *, plan=None):
    """The grouped periodic kernel with the single-token lanes and rows per thread.

    Each work unit decodes one expert's weights once for up to four slots and keeps
    one accumulator per slot. A fused router can supply its plan directly."""
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    if single_token_path(side, x_div) != "periodic":
        raise ValueError("grouped invariance is only defined for periodic sides")
    ns = int(eids.size)
    sg, rps, lpr = (4 if side.n_cols == 2048 else 8), 4, 16
    if plan is None:
        ids = (eids if eids.dtype == mx.uint32 else eids.astype(mx.uint32)).reshape(-1)
        plan = fk._make_moe_plan_only_kernel(side.fids, plan_cap=256, n_experts=128)(
            inputs=[ids, side.exp_fid, fk._u32(ns)],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(513,)],
            output_dtypes=[mx.uint32],
        )[0]
    elif plan.dtype != mx.uint32 or plan.size not in (129, 513) or ns > plan.size // 2:
        raise ValueError("invalid expert plan for this block")
    ntg = fk._moe_row_blocks(side.m_rows, side.n_cols, sg, rps, lpr)
    kernel = grouped_kernel(side.n_cols, tuple(side.fids), rps, sg, lpr)
    tail = (
        [(x if x_raw is None else x_raw).reshape(-1), *side._nv_args]
        if side.has_nvfp4
        else []
    )
    return kernel(
        inputs=[
            x.reshape(-1),
            side.codes,
            side.scales,
            side._kern_fid,
            side.exp_code_off,
            side.exp_scale_off,
            *side._lut_args,
            plan,
            fk._u32(side.m_rows, x_div, ntg, 1 + plan.size // 2),
            *tail,
        ],
        grid=(ntg * sg * 32, ns, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(ns, side.m_rows)],
        output_dtypes=[mx.float32],
    )[0]


def rotate_rows(
    x,
    signs,
    n_signs=1,
    T=None,
    split_qkv=False,
    out_dtype=None,
    transpose_for_sg8=False,
    pad_zero_row=False,
):
    """`rht_in_2304_fast` that never takes its 64-row sg8 kernel.

    A one-token QKV rotation has five output rows and uses the per-row kernel. A
    block of T tokens has 5·T rows and switches to the sg8 kernel at T ≥ 13. This
    splits such blocks into chunks below 64 rows and reassembles the sign-major
    `[n_signs, T, 2304]` layout."""
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    out_dtype = mx.float16 if out_dtype is None else out_dtype
    if T is None:
        T = int(x.size) // (2304 * (3 if split_qkv else 1))
    n = 5 if split_qkv else n_signs
    call = dict(n_signs=n_signs, split_qkv=split_qkv, out_dtype=out_dtype)
    if transpose_for_sg8 or n * T < 64:
        return fk.rht_in_2304_fast(
            x,
            signs,
            T=T,
            transpose_for_sg8=transpose_for_sg8,
            pad_zero_row=pad_zero_row,
            **call,
        )
    xs = x.reshape(3, T, 2304) if split_qkv else x.reshape(T, 2304)
    step = max(1, 63 // n)
    parts = []
    for a in range(0, T, step):
        b = min(T, a + step)
        chunk = xs[:, a:b] if split_qkv else xs[a:b]
        parts.append(fk.rht_in_2304_fast(chunk, signs, T=b - a, **call).reshape(n, b - a, 2304))
    out = mx.concatenate(parts, axis=1).reshape(n * T, 2304)
    if pad_zero_row:
        out = mx.concatenate([out, mx.zeros((1, 2304), dtype=out.dtype)], axis=0)
    return out


def direct_swiglu(gu, signs, gate_cap, up_cap, also_raw):
    """`swiglu_rht_1152_evolved` with its eight-slot configuration for any slot count."""
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling import specevolve_kernels as se

    n = int(gu.shape[0])
    mpp, parts, sg = (False, 3, 9) if also_raw else (True, 3, 4)
    fixed = gate_cap == 4.0 and up_cap == 25.0
    args = [gu.reshape(n, 2304), signs.reshape(-1), fk._paley_b_flat(1152).reshape(-1)]
    if not fixed:
        args.append(se._sw_caps(float(gate_cap), float(up_cap)))
    kernel = se._sw_kernel(mpp, 1, parts, sg, also_raw, False, False, False, fixed)
    count = 1 + int(also_raw)
    out = kernel(
        inputs=args,
        grid=(sg * 32, n * parts, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(n, 1152)] * count,
        output_dtypes=[mx.float16] * count,
    )
    return (out[0], out[1]) if also_raw else out[0]


def dense_rows(stage, x_rot_f16, T):
    """The evolved single-token dot kernel with T independent accumulators.

    `_ds_vector` keeps one FMA chain per token and output row, so widening `t` only
    adds accumulators. Weights are decoded once per block instead of once per token."""
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling import specevolve_kernels as se

    if not (
        stage._use_evolved
        and not stage._matrix_luts
        and fk._has_mpp()
        and stage.n % 16 == 0
    ):
        return lut_rows(stage, x_rot_f16, T)
    if T > PAIR:
        # Wider accumulators spill registers. Pairs keep each token's chain unchanged.
        x = x_rot_f16.reshape(stage.n_mats, T, stage.n)
        return mx.concatenate(
            [
                dense_rows(stage, mx.contiguous(x[:, i : i + PAIR]), min(PAIR, T - i))
                for i in range(0, T, PAIR)
            ],
            axis=0,
        )
    fs = tuple(sorted(set(stage.fids)))
    large = stage.total_out >= 32768
    sg, lanes, rps = (4, 8, 4) if large else (2, 16, 2)
    m = sg * 32 // lanes * rps
    limit = 640 if large else 0
    slices = stage._slices_tuple
    counts = [(hi - lo + m - 1) // m for lo, hi in slices]
    blocks = sum(min(c, limit) if limit else c for c in counts)
    run = se._ds_kernel("dot", stage.n, fs, m, T, 0, sg, lanes, rps, limit, 1)
    return run(
        inputs=[
            x_rot_f16.reshape(-1),
            stage.codes,
            stage.scales,
            stage.levels,
            stage.dims,
            se._ds_meta(stage.total_out, len(slices), T),
        ]
        + [stage.fast_luts[se._DS_LUT[f]] for f in fs if f < 7],
        grid=(blocks * 32 * sg, 1, 1),
        threadgroup=(32 * sg, 1, 1),
        output_shapes=[(T, stage.total_out)],
        output_dtypes=[mx.float32],
    )[0]


def lut_rows(stage, x_rot_f16, T):
    """The single-token dense kernel's geometry (rows and SIMD groups) compiled for T tokens.

    A hypothesis until the bits match: the kernel template takes T as a parameter."""
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    if fk._is_m4():
        raise ValueError("expected M5 dispatch geometry")
    rps, sg, ntg = (2, 4, 160) if stage.total_out <= 3072 else (2, 8, 160)
    if stage.n == 8192 and stage.total_out == 256:
        rps, sg = 1, 2
    elif stage._matrix_luts:
        if stage.total_out <= 512:
            sg = 2
        elif stage.n == 256:
            rps = 1
    kernel = fk._make_dense_stage_kernel(
        stage.n,
        stage.fids,
        T,
        rps=rps,
        sg=sg,
        stage_rtr=stage._stage_rtr,
        matrix_luts=stage._matrix_luts,
    )
    return kernel(
        template=[("N_MATS", stage.n_mats)],
        inputs=[
            x_rot_f16.reshape(-1),
            stage.codes,
            stage.scales,
            stage.levels,
            stage.dims,
            *stage._lut_args,
            fk._u32(stage.total_out, stage.n_mats, ntg),
        ],
        grid=(ntg * sg * 32, 1, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(T, stage.total_out)],
        output_dtypes=[mx.float32],
    )[0]


def dense_measure(layers=(0, 6, 23), widths=WIDTHS, reps=11, batch=8):
    """Bits and time for attention projections and the head inside the loaded model."""
    import mlx.core as mx

    from .engine import Engine
    from runtime_mlx.inkling.generate import _unwrap_model

    engine = Engine("none", 32)
    model = _unwrap_model(engine.rt.model)
    mx.random.seed(17)
    rng = random.Random(1217)
    stages = [(f"layer{i}.qkv", model.layers[i].qkv_stage) for i in layers]
    stages += [(f"layer{i}.out", model.layers[i].o_stage) for i in layers]
    stages.append(("head", model.lm_head.stage))
    start = host.sample()
    results = []
    for name, stage in stages:
        for T in widths:
            x = mx.random.normal((stage.n_mats, T, stage.n)).astype(mx.float16)
            mx.eval(x)
            calls = dict(
                native=lambda: stage.matmul_rotated_f16(x, T),
                per_row=lambda: mx.concatenate(
                    [
                        stage.matmul_rotated_f16(mx.contiguous(x[:, i : i + 1]), 1)
                        for i in range(T)
                    ]
                ),
                invariant=lambda: dense_rows(stage, x, T),
            )
            out = {k: fn() for k, fn in calls.items()}
            mx.eval(*out.values())
            ms = {k: [] for k in calls}
            order = list(calls)
            for _ in range(reps):
                rng.shuffle(order)
                for k in order:
                    queued = [calls[k]() for _ in range(batch)]
                    mx.synchronize()
                    t0 = time.perf_counter_ns()
                    mx.eval(*queued)
                    mx.synchronize()
                    ms[k].append((time.perf_counter_ns() - t0) / (1e6 * batch))
            results.append(
                dict(
                    stage=name,
                    width=T,
                    evolved=bool(stage._use_evolved and not stage._matrix_luts),
                    invariant_equals_per_row=same_bits(
                        mx, out["invariant"], out["per_row"]
                    ),
                    native_equals_per_row=same_bits(mx, out["native"], out["per_row"]),
                    median_ms={k: statistics.median(v) for k, v in ms.items()},
                )
            )
    end = host.sample()
    return dict(
        machine=engine.machine,
        reps=reps,
        batch=batch,
        description="Dense attention projections and vocabulary head with synthetic rotated FP16 inputs. Bits compared with one-token calls.",
        all_invariant=all(r["invariant_equals_per_row"] for r in results),
        thermal=[start["thermal"], end["thermal"]],
        issues=host.issues(start, end),
        stages=results,
    )


def head_rows(head, x2):
    """`PackedLMHead._ordered_logits` through its single-token rotation and dot kernel."""
    import mlx.core as mx
    from runtime_mlx.inkling.fast_kernels import rht_in_2304_fast

    if not head._fast:
        raise ValueError("expected the fast packed head")
    T = int(x2.shape[0])
    # The rotation switches kernels once n_signs * T reaches 64. Stay below it.
    step = max(1, 63 // head.nb)
    parts = [
        rht_in_2304_fast(
            mx.contiguous(x2[i : i + step]),
            head.stage.signs_in,
            n_signs=head.nb,
            T=min(step, T - i),
            out_dtype=mx.float16,
        ).reshape(head.nb, -1, 2304)
        for i in range(0, T, step)
    ]
    x_rot = mx.concatenate(parts, axis=1).reshape(-1, 2304)
    return dense_rows(head.stage, x_rot, T)


def project(layer, raw, rotated, eids, side_fn=None, *, plans=None):
    """Batch-invariant `PackedMoE._project_fast` for static top-eight routing."""
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling.kernels import rotate_trellis_output

    if not fk._has_mpp():
        raise ValueError("expected the M5 evolved single-token path")
    side_fn = side_fn or direct_side
    if plans is not None and (side_fn is not grouped_side or len(plans) != 2):
        raise ValueError("only grouped experts take gate/up and down plans")
    if plans is None:
        gu = side_fn(layer.gu_unified, rotated, eids, 8, raw)
    else:
        gu = grouped_side(layer.gu_unified, rotated, eids, 8, raw, plan=plans[0])
    if layer.gu_signs_out is not None:
        # Batched over independent rows with fixed matrix shapes. The probe checks bits.
        gu = rotate_trellis_output(
            gu, layer.gu_signs_out, layer.gu_unified.nv_mask(eids)
        )
    need_raw = layer.dn_unified.has_nvfp4
    activation = direct_swiglu(
        gu,
        layer.dn_signs_in,
        layer.cfg.mlp_gate_softcap,
        layer.cfg.mlp_up_softcap,
        need_raw,
    )
    act_rot, act_raw = activation if need_raw else (activation, None)
    if plans is None:
        return side_fn(layer.dn_unified, act_rot, eids, 1, act_raw)
    return grouped_side(layer.dn_unified, act_rot, eids, 1, act_raw, plan=plans[1])


def per_row(layer, raw, rotated, eids):
    import mlx.core as mx
    from runtime_mlx.inkling import model as m

    parts = []
    for i in range(eids.size // 8):
        ids = eids[8 * i : 8 * (i + 1)]
        plan = m.plan_unified_moe_evolved(ids) if m._has_mpp() else None
        parts.append(
            layer._project_fast(
                raw[i : i + 1], rotated[i : i + 1], ids, None, evolved_plan=plan
            )
        )
    return mx.concatenate(parts, axis=0)


def routes(width, rng, shared):
    """Distinct experts per token. `shared` of each token's eight repeat the previous token."""
    rows = [rng.sample(range(128), 8)]
    for _ in range(width - 1):
        keep = rng.sample(rows[-1], shared)
        rest = rng.sample([e for e in range(128) if e not in keep], 8 - shared)
        rows.append(keep + rest)
    return [e for row in rows for e in row]


def native_plans(layer, eids):
    import mlx.core as mx
    from runtime_mlx.inkling.fast_kernels import _make_moe_plan_only_kernel, _u32

    plans = []
    n = int(eids.size)
    for side in (layer.gu_unified, layer.dn_unified):
        cap = 256 if side._periodic or n > 64 else 64
        plans.append(
            _make_moe_plan_only_kernel(side.fids, plan_cap=cap, n_experts=128)(
                inputs=[eids, side.exp_fid, _u32(n)],
                grid=(128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1 + 2 * cap,)],
                output_dtypes=[mx.uint32],
            )[0]
        )
    return plans


def same_bits(mx, a, b):
    return (
        a.shape == b.shape
        and mx.array_equal(mx.view(a, mx.uint32), mx.view(b, mx.uint32)).item()
    )


def case(layer, width, shared, reps, batch, rng):
    import mlx.core as mx

    raw = mx.random.normal((width, 2304)).astype(mx.float16)
    rotated = mx.random.normal((width, 2304)).astype(mx.float16)
    eids = mx.array(routes(width, rng, shared), mx.uint32)
    gu_plan, dn_plan = native_plans(layer, eids)
    mx.eval(raw, rotated, eids, gu_plan, dn_plan)
    calls = dict(
        native=lambda: layer._project_fast(raw, rotated, eids, None, gu_plan, dn_plan),
        per_row=lambda: per_row(layer, raw, rotated, eids),
        invariant=lambda: project(layer, raw, rotated, eids),
        grouped=lambda: project(layer, raw, rotated, eids, grouped_side),
    )
    out = {k: fn() for k, fn in calls.items()}
    mx.eval(*out.values())
    if not all(mx.all(mx.isfinite(y)).item() for y in out.values()):
        raise RuntimeError("non-finite projection")
    ms = {k: [] for k in calls}
    order = list(calls)
    for _ in range(reps):
        rng.shuffle(order)
        for k in order:
            queued = [calls[k]() for _ in range(batch)]
            mx.synchronize()
            start = time.perf_counter_ns()
            mx.eval(*queued)
            mx.synchronize()
            ms[k].append((time.perf_counter_ns() - start) / (1e6 * batch))
    return dict(
        width=width,
        shared=shared,
        unique=len(set(eids.tolist())),
        invariant_equals_per_row=same_bits(mx, out["invariant"], out["per_row"]),
        native_equals_per_row=same_bits(mx, out["native"], out["per_row"]),
        grouped_equals_per_row=same_bits(mx, out["grouped"], out["per_row"]),
        median_ms={k: statistics.median(v) for k, v in ms.items()},
    )


def measure(reps=11, batch=8, layers=LAYERS, widths=WIDTHS):
    check_assets()
    import mlx.core as mx

    machine = host.identity()
    if machine["chip"] != "Apple M5":
        raise ValueError("this probe targets the base M5")
    mx.random.seed(16)
    rng = random.Random(1216)
    results = []
    start = None
    for index in layers:
        layer = load_layer(index)
        info = dict(
            layer=index,
            single_token=[
                single_token_path(layer.gu_unified, 8),
                single_token_path(layer.dn_unified, 1),
            ],
            gu_rotation=layer.gu_signs_out is not None,
            dn_nvfp4=layer.dn_unified.has_nvfp4,
            cases=[],
        )
        case(layer, 4, 2, 1, 1, rng)  # compile outside the sampled interval
        if start is None:
            start = host.sample()
        for width in widths:
            for shared in (0, 4):
                info["cases"].append(case(layer, width, shared, reps, batch, rng))
        results.append(info)
        del layer
        mx.clear_cache()
    end = host.sample()
    flat = [c for r in results for c in r["cases"]]
    return dict(
        machine=machine,
        reps=reps,
        batch=batch,
        description="Gate/up, SwiGLU and down for one block on a real packed layer. Synthetic FP16 activations and routes. Bits compared with one-row calls before timing.",
        all_invariant=all(c["invariant_equals_per_row"] for c in flat),
        all_grouped=all(c["grouped_equals_per_row"] for c in flat),
        native_differs=sum(not c["native_equals_per_row"] for c in flat),
        thermal=[start["thermal"], end["thermal"]],
        issues=host.issues(start, end),
        layers=results,
    )
