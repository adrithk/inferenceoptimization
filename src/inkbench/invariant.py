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
_PLAN_C8 = {}
_GROUPED_C8 = {}


def _plan_c8_kernel(fids, plan_cap=256, n_experts=128):
    """Single-threadgroup compaction of up to 8 slots per expert work unit."""
    key = (fids, plan_cap, n_experts)
    if key in _PLAN_C8:
        return _PLAN_C8[key]
    import mlx.core as mx

    n_tg = 128 if n_experts <= 128 else 256
    n_simds = n_tg // 32
    lines = [
        "const uint tid = thread_position_in_threadgroup.x;",
        "const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;",
        "const uint n_slots = meta[0];",
        f"threadgroup uint tg_eids[{plan_cap}], tg_wsum[{len(fids)}][{n_simds}], tg_fbase[{len(fids)}];",
        f"for (uint idx = tid; idx < n_slots; idx += {n_tg}u) tg_eids[idx] = expert_ids[idx];",
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        "uint my_cnt = 0u, my_nu = 0u, my_fid = 99u;",
        f"if (tid < {n_experts}u) {{",
        "    for (uint s = 0; s < n_slots; s++) my_cnt += (tg_eids[s] == tid);",
        "    my_nu = (my_cnt + 7u) >> 3;",
        "    if (my_cnt > 0u) my_fid = exp_fid[tid];",
        "}",
    ]
    a = lines.append
    for fi, fid in enumerate(fids):
        a(f"uint pfx_{fi} = 0u;")
        a(
            f"if (tid < {n_experts}u) {{ uint u_f = (my_fid == {fid}u) ? my_nu : 0u; "
            f"pfx_{fi} = simd_prefix_exclusive_sum(u_f); uint ws = simd_sum(u_f); "
            f"if (lane == 0u) tg_wsum[{fi}][simd] = ws; }} else if (lane == 0u) {{ tg_wsum[{fi}][simd] = 0u; }}"
        )
    a("threadgroup_barrier(mem_flags::mem_threadgroup);")
    a("if (tid == 0u) { uint acc = 0u;")
    for fi in range(len(fids)):
        ws_sum = " + ".join(f"tg_wsum[{fi}][{s}]" for s in range(n_simds))
        a(f"    tg_fbase[{fi}] = acc; acc += {ws_sum};")
    a("    plan[0] = acc; }")
    a("threadgroup_barrier(mem_flags::mem_threadgroup);")
    a(f"if (tid < {n_experts}u && my_cnt > 0u) {{ uint dst = 0u;")
    for fi, fid in enumerate(fids):
        a(
            f"    if (my_fid == {fid}u) {{ uint wb = tg_fbase[{fi}]; "
            f"for (uint w = 0; w < simd; w++) wb += tg_wsum[{fi}][w]; dst = wb + pfx_{fi}; }}"
        )
    a("    uint pk0 = 0u, pk1 = 0u, count = 0u;")
    a("    for (uint s = 0; s < n_slots; s++) {")
    a("        if (tg_eids[s] != tid) continue;")
    a("        if (count < 4u) pk0 |= s << (8u * count); else pk1 |= s << (8u * (count - 4u));")
    a("        count++;")
    a("        if (count == 8u || count == my_cnt) {")
    a(
        f"            plan[1u + dst] = tid | (count << 8u); "
        f"plan[{1 + plan_cap}u + dst] = pk0; plan[{1 + 2 * plan_cap}u + dst] = pk1;"
    )
    a("            dst++; my_cnt -= count; count = 0u; pk0 = 0u; pk1 = 0u;")
    a("        }")
    a("    }")
    a("}")
    tag = "_".join(str(f) for f in fids)
    _PLAN_C8[key] = mx.fast.metal_kernel(
        name=f"ink_plan_c8_f{tag}_pc{plan_cap}_e{n_experts}",
        input_names=["expert_ids", "exp_fid", "meta"],
        output_names=["plan"],
        source="\n".join(lines),
    )
    return _PLAN_C8[key]


def _grouped_wide_kernel(n, active_fids, scalar_fids, rps, sg, lpr, max_c):
    """Exact active-format periodic MoE kernel with hoisted FP32 activations and up to 8 slots/unit."""
    key = (n, active_fids, scalar_fids, rps, sg, lpr, max_c)
    if key in _GROUPED_C8:
        return _GROUPED_C8[key]
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling.kernels import _TrellisWindow

    lpr = math.gcd(n // 16, lpr)
    iters = n // (lpr * 16)
    groups_per_simd = 32 // lpr
    shift_lane = int(round(math.log2(lpr)))
    mask_lane = lpr - 1
    has_nv = 7 in active_fids

    header = [f"#define SG {sg}u\n#define RPS {rps}u\n"]
    ha = header.append

    def x_ptr_expr(base, s):
        return f"{base} + (ulong)((x_div == 1u) ? {s} : ((x_div == 8u) ? ({s} >> 3) : ({s} / x_div))) * {n}u"

    for fid in active_fids:
        if fid == 7:
            wpr_nv, spr_nv = n // 8, n // 16
            for c_val in range(1, min(max_c, 4) + 1):
                inner = (rps // 2) if (c_val >= 3 and rps >= 4) else rps
                passes = rps // inner
                ha(
                    f"inline void cw_f7_c{c_val}("
                    "const device half* x_raw, const device uint* ecodes, const device uchar* env_scales, float eouter, "
                    "const threadgroup half2* tg_e2m1p, const threadgroup half* tg_e4m3, "
                    "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint p0, uint hl) {"
                )
                for b in range(c_val):
                    ha(f"    const uint s{b} = (p0 >> {b * 8}u) & 0xFFu;")
                    ha(f"    const device half* xp{b} = {x_ptr_expr('x_raw', f's{b}')};")
                ha(f"    for (uint pp = 0; pp < {passes}u; pp++) {{ const uint rb0 = r0 + pp * {inner}u;")
                for b in range(c_val):
                    ha(f"        float acc{b}[{inner}]; for (uint r = 0; r < {inner}u; r++) acc{b}[r] = 0.0f;")
                ha(f"        for (uint it = 0; it < {iters}u; it++) {{")
                ha(f"            const uint c = hl + {lpr}u * it, col0 = c * 16u;")
                for b in range(c_val):
                    ha(f"            float4 xf{b}[4];")
                    for q in range(4):
                        ha(f"            xf{b}[{q}] = float4(*(const device half4*)(xp{b} + col0 + {q * 4}u));")
                ha(f"            #pragma unroll\n            for (uint r = 0; r < {inner}u; r++) {{")
                ha("                const uint row = min(rb0 + r, m_rows - 1u);")
                ha(f"                const uint2 ab = *(const device uint2*)(ecodes + (ulong)row * {wpr_nv}u + 2u * c);")
                ha(f"                const float bsc = (float)tg_e4m3[env_scales[(ulong)row * {spr_nv}u + c]];")
                ha("                const float4 wv0 = float4(float2(tg_e2m1p[ab.x & 255u]), float2(tg_e2m1p[(ab.x >> 8u) & 255u]));")
                ha("                const float4 wv1 = float4(float2(tg_e2m1p[(ab.x >> 16u) & 255u]), float2(tg_e2m1p[ab.x >> 24u]));")
                ha("                const float4 wv2 = float4(float2(tg_e2m1p[ab.y & 255u]), float2(tg_e2m1p[(ab.y >> 8u) & 255u]));")
                ha("                const float4 wv3 = float4(float2(tg_e2m1p[(ab.y >> 16u) & 255u]), float2(tg_e2m1p[ab.y >> 24u]));")
                for b in range(c_val):
                    ha(
                        f"                acc{b}[r] += (dot(wv0, xf{b}[0]) + dot(wv1, xf{b}[1]) "
                        f"+ dot(wv2, xf{b}[2]) + dot(wv3, xf{b}[3])) * bsc;"
                    )
                ha("            }")
                ha("        }")
                ha(f"        #pragma unroll\n        for (uint r = 0; r < {inner}u; r++) {{")
                for b in range(c_val):
                    ha(f"            float sv{b} = acc{b}[r];")
                    st = lpr // 2
                    while st >= 1:
                        ha(f"            sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
                        st //= 2
                    ha(f"            if (hl == 0u && rb0 + r < m_rows) y[(ulong)s{b} * y_stride + rb0 + r] = sv{b} * eouter;")
                ha("        }")
                ha("    }")
                ha("}")
            for c_val in range(5, max_c + 1):
                ha(
                    f"inline void cw_f7_c{c_val}("
                    "const device half* x_raw, const device uint* ecodes, const device uchar* env_scales, float eouter, "
                    "const threadgroup half2* tg_e2m1p, const threadgroup half* tg_e4m3, "
                    "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint p0, uint p1, uint hl) {"
                )
                for b in range(c_val):
                    sp = "p0" if b < 4 else "p1"
                    ha(f"    const uint s{b} = ({sp} >> {(b & 3) * 8}u) & 0xFFu;")
                    ha(f"    const device half* xp{b} = {x_ptr_expr('x_raw', f's{b}')};")
                ha("    for (uint r = 0; r < RPS; r++) {")
                ha("        const uint row = min(r0 + r, m_rows - 1u);")
                for b in range(c_val):
                    ha(f"        float acc{b} = 0.0f;")
                ha("        #pragma clang loop unroll(disable)")
                ha(f"        for (uint it = 0; it < {iters}u; it++) {{")
                ha(f"            const uint c = hl + {lpr}u * it, col0 = c * 16u;")
                ha(f"            const uint2 ab = *(const device uint2*)(ecodes + (ulong)row * {wpr_nv}u + 2u * c);")
                ha(f"            const float bsc = (float)tg_e4m3[env_scales[(ulong)row * {spr_nv}u + c]];")
                ha("            const float4 wv0 = float4(float2(tg_e2m1p[ab.x & 255u]), float2(tg_e2m1p[(ab.x >> 8u) & 255u]));")
                ha("            const float4 wv1 = float4(float2(tg_e2m1p[(ab.x >> 16u) & 255u]), float2(tg_e2m1p[ab.x >> 24u]));")
                ha("            const float4 wv2 = float4(float2(tg_e2m1p[ab.y & 255u]), float2(tg_e2m1p[(ab.y >> 8u) & 255u]));")
                ha("            const float4 wv3 = float4(float2(tg_e2m1p[(ab.y >> 16u) & 255u]), float2(tg_e2m1p[ab.y >> 24u]));")
                for b in range(c_val):
                    ha(
                        f"            {{ const device half4* xb = (const device half4*)(xp{b} + col0); "
                        f"acc{b} += (dot(wv0, float4(xb[0])) + dot(wv1, float4(xb[1])) "
                        f"+ dot(wv2, float4(xb[2])) + dot(wv3, float4(xb[3]))) * bsc; }}"
                    )
                ha("        }")
                for b in range(c_val):
                    ha(f"        float sv{b} = acc{b};")
                    st = lpr // 2
                    while st >= 1:
                        ha(f"        sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
                        st //= 2
                    ha(f"        if (hl == 0u && r0 + r < m_rows) y[(ulong)s{b} * y_stride + r0 + r] = sv{b} * eouter;")
                ha("    }")
                ha("}")
            continue

        wpr_c = fk._trellis_wpr(n, fid)
        window = _TrellisWindow(fk._RTR_FORMAT[fid], n, 16)
        span = window.offsets[0] + 12
        max_off = 32 - math.gcd(32, window.bits)
        loads = (span + max_off + 31) // 32
        n_words = (span + 31) // 32
        states = []
        for bit in window.offsets:
            wi, off = divmod(bit, 32)
            if off + 12 <= 32:
                states.append(f"extract_bits(w{wi}, {off}u, 12u)")
            else:
                states.append(f"(((w{wi} >> {off}u) | (w{wi + 1} << {32 - off}u)) & 4095u)")

        for c_val in range(1, min(max_c, 4) + 1):
            inner = (rps // 2) if (c_val >= 3 and rps >= 4) else rps
            passes = rps // inner
            ha(
                f"inline void cw_f{fid}_c{c_val}("
                "const device half* x, const device uint* ecodes, const device half* escales, const device half* lut, "
                "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint p0, uint hl) {"
            )
            for b in range(c_val):
                ha(f"    const uint s{b} = (p0 >> {b * 8}u) & 0xFFu;")
                ha(f"    const device half* xp{b} = {x_ptr_expr('x', f's{b}')};")
            ha(f"    for (uint pp = 0; pp < {passes}u; pp++) {{ const uint rb0 = r0 + pp * {inner}u;")
            for b in range(c_val):
                ha(f"        float acc{b}[{inner}]; for (uint r = 0; r < {inner}u; r++) acc{b}[r] = 0.0f;")
            ha(f"        for (uint it = 0; it < {iters}u; it++) {{")
            ha(f"            const uint c = hl + {lpr}u * it, col0 = c * 16u;")
            for b in range(c_val):
                ha(f"            float4 xf{b}[4];")
                for q in range(4):
                    ha(f"            xf{b}[{q}] = float4(*(const device half4*)(xp{b} + col0 + {q * 4}u));")
            ha(f"            const uint bit_base = ({window.chunks - 1}u - c) * {window.bits}u, word_base = bit_base >> 5;")
            if max_off:
                ha("            const uint sh = bit_base & 31u;")
            ha(f"            #pragma unroll\n            for (uint r = 0; r < {inner}u; r++) {{")
            ha("                const uint row = min(rb0 + r, m_rows - 1u);")
            ha(f"                const device uint* stream = ecodes + (ulong)row * {wpr_c}u + word_base;")
            for i in range(loads):
                ha(f"                const uint raw{i} = word_base + {i}u < {window.wpr}u ? stream[{i}] : 0u;")
            for i in range(n_words):
                val = f"raw{i}"
                if max_off:
                    val += " >> sh"
                    if i + 1 < loads:
                        val += f" | (sh ? raw{i + 1} << (32u - sh) : 0u)"
                ha(f"                const uint w{i} = {val};")
            for q in range(4):
                vals = ", ".join(f"lut[{s_e}]" for s_e in states[q * 4 : q * 4 + 4])
                ha(f"                {{ const float4 vf = float4(half4({vals}));")
                for b in range(c_val):
                    ha(f"                  acc{b}[r] += dot(vf, xf{b}[{q}]);")
                ha("                }")
            ha("            }")
            ha("        }")
            ha(f"        #pragma unroll\n        for (uint r = 0; r < {inner}u; r++) {{")
            ha("            const float sc = (float)escales[min(rb0 + r, m_rows - 1u)];")
            for b in range(c_val):
                ha(f"            float sv{b} = acc{b}[r];")
                st = lpr // 2
                while st >= 1:
                    ha(f"            sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
                    st //= 2
                ha(f"            if (hl == 0u && rb0 + r < m_rows) y[(ulong)s{b} * y_stride + rb0 + r] = sv{b} * sc;")
            ha("        }")
            ha("    }")
            ha("}")

        for c_val in range(5, max_c + 1):
            ha(
                f"inline void cw_f{fid}_c{c_val}("
                "const device half* x, const device uint* ecodes, const device half* escales, const device half* lut, "
                "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint p0, uint p1, uint hl) {"
            )
            for b in range(c_val):
                sp = "p0" if b < 4 else "p1"
                ha(f"    const uint s{b} = ({sp} >> {(b & 3) * 8}u) & 0xFFu;")
                ha(f"    const device half* xp{b} = {x_ptr_expr('x', f's{b}')};")
            ha("    for (uint r = 0; r < RPS; r++) {")
            ha("        const uint row = min(r0 + r, m_rows - 1u);")
            for b in range(c_val):
                ha(f"        float acc{b} = 0.0f;")
            ha(f"        const device uint* rcodes = ecodes + (ulong)row * {wpr_c}u;")
            ha("        #pragma clang loop unroll(disable)")
            ha(f"        for (uint it = 0; it < {iters}u; it++) {{")
            ha(f"            const uint c = hl + {lpr}u * it, col0 = c * 16u;")
            ha(f"            const uint bit_base = ({window.chunks - 1}u - c) * {window.bits}u, word_base = bit_base >> 5;")
            if max_off:
                ha("            const uint sh = bit_base & 31u;")
            ha("            const device uint* stream = rcodes + word_base;")
            for i in range(loads):
                ha(f"            const uint raw{i} = word_base + {i}u < {window.wpr}u ? stream[{i}] : 0u;")
            for i in range(n_words):
                val = f"raw{i}"
                if max_off:
                    val += " >> sh"
                    if i + 1 < loads:
                        val += f" | (sh ? raw{i + 1} << (32u - sh) : 0u)"
                ha(f"            const uint w{i} = {val};")
            for q in range(4):
                vals = ", ".join(f"lut[{s_e}]" for s_e in states[q * 4 : q * 4 + 4])
                ha(f"            {{ const float4 vf = float4(half4({vals}));")
                for b in range(c_val):
                    ha(f"              acc{b} += dot(vf, float4(*(const device half4*)(xp{b} + col0 + {q * 4}u)));")
                ha("            }")
            ha("        }")
            ha("        const float sc = (float)escales[row];")
            for b in range(c_val):
                ha(f"        float sv{b} = acc{b};")
                st = lpr // 2
                while st >= 1:
                    ha(f"        sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
                    st //= 2
                ha(f"        if (hl == 0u && r0 + r < m_rows) y[(ulong)s{b} * y_stride + r0 + r] = sv{b} * sc;")
            ha("    }")
            ha("}")

    lines = []
    a = lines.append
    a("const uint tg = threadgroup_position_in_grid.x, u = threadgroup_position_in_grid.y;")
    a("if (u >= plan[0]) return;")
    a("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
    a(f"const uint hw = lane >> {shift_lane}u, hl = lane & {mask_lane}u, tid = simd * 32u + lane;")
    a("const uint m_rows = meta[0], x_div = meta[1], ntg = meta[2], p0_off = meta[3], p1_off = meta[4];")
    a("const uint ec = plan[1u + u], eid = ec & 0xFFu, cnt = ec >> 8u, p0 = plan[p0_off + u];")
    if max_c > 4:
        a("const uint p1 = p1_off ? plan[p1_off + u] : 0u;")
    a("const uint fid = exp_fid[eid];")
    if has_nv:
        a("threadgroup half2 tg_e2m1p[256]; threadgroup half tg_e4m3[256];")
        a(
            f"if (fid == 7u) {{ for (uint idx = tid; idx < 256u; idx += {sg * 32}u) "
            "{ tg_e2m1p[idx] = half2(lut_e2m1[idx & 15u], lut_e2m1[idx >> 4u]); tg_e4m3[idx] = lut_e4m3[idx]; } }"
        )
        a("threadgroup_barrier(mem_flags::mem_threadgroup);")
    a(f"const uint r0 = ((tg * SG + simd) * {groups_per_simd}u + hw) * RPS;")
    a("if (r0 < m_rows) {")
    a("    const device uint* ecodes = codes + exp_code_off[eid];")
    a("    const device half* escales = scales + exp_scale_off[eid];")
    a("    switch (fid) {")
    for fid in active_fids:
        a(f"      case {fid}u:")
        if fid == 7:
            a("        { const device uchar* env_s = nv_scales + exp_nv_scale_off[eid]; const float eout = nv_outer[eid];")
            for cv in range(1, max_c + 1):
                kw = "if" if cv == 1 else ("else" if cv == max_c else "else if")
                cond = f" (cnt == {cv}u)" if cv < max_c else ""
                p_args = "p0, hl" if cv <= 4 else "p0, p1, hl"
                a(f"          {kw}{cond} cw_f7_c{cv}(x_raw, ecodes, env_s, eout, tg_e2m1p, tg_e4m3, y, r0, m_rows, m_rows, x_div, {p_args});")
            a("        } break;")
        else:
            lut_arg = f"(scalar_luts + {scalar_fids.index(fid) * 4096}u)"
            for cv in range(1, max_c + 1):
                kw = "if" if cv == 1 else ("else" if cv == max_c else "else if")
                cond = f" (cnt == {cv}u)" if cv < max_c else ""
                p_args = "p0, hl" if cv <= 4 else "p0, p1, hl"
                a(f"        {kw}{cond} cw_f{fid}_c{cv}(x, ecodes, escales, {lut_arg}, y, r0, m_rows, m_rows, x_div, {p_args});")
            a("        break;")
    a("    }")
    a("}")
    in_names = ["x", "codes", "scales", "exp_fid", "exp_code_off", "exp_scale_off", "scalar_luts", "plan", "meta"]
    if has_nv:
        in_names += ["x_raw", "nv_scales", "exp_nv_scale_off", "nv_outer", "lut_e2m1", "lut_e4m3"]
    tag = "_".join(str(f) for f in active_fids)
    _GROUPED_C8[key] = mx.fast.metal_kernel(
        name=f"ink_pmoe_l1_w{max_c}_n{n}_f{tag}_r{rps}_s{sg}_l{lpr}",
        input_names=in_names,
        output_names=["y"],
        header="\n".join(header),
        source="\n".join(lines),
    )
    return _GROUPED_C8[key]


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

    Uses lean active-format shaders with hoisted FP32 activations and groups up to
    eight slots per expert work unit when T >= 5 (ns > 32) while keeping zero extra
    plan overhead for T <= 4 via the fused router plan."""
    import mlx.core as mx
    import numpy as np
    from runtime_mlx.inkling import fast_kernels as fk

    if single_token_path(side, x_div) != "periodic":
        raise ValueError("grouped invariance is only defined for periodic sides")
    ns = int(eids.size)
    sg, rps, lpr = (4 if side.n_cols == 2048 else 8), 4, 16
    if not hasattr(side, "_active_fids"):
        side._active_fids = tuple(sorted(set(np.asarray(side.exp_fid).tolist())))
        side._scalar_fids = fk._moe_scalar_fids(tuple(side.fids))
    active_fids = side._active_fids
    scalar_fids = side._scalar_fids
    wide_ok = all(f == 7 or f in fk._RTR_FORMAT for f in active_fids) and side.n_experts == 128

    if wide_ok:
        max_c = 8 if ns > 32 else 4
        if max_c == 8:
            ids = (eids if eids.dtype == mx.uint32 else eids.astype(mx.uint32)).reshape(-1)
            plan_cap = 256
            plan_arr = _plan_c8_kernel(active_fids, plan_cap=plan_cap, n_experts=side.n_experts)(
                inputs=[ids, side.exp_fid, fk._u32(ns)],
                grid=(128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1 + 3 * plan_cap,)],
                output_dtypes=[mx.uint32],
            )[0]
            p0_off, p1_off = 1 + plan_cap, 1 + 2 * plan_cap
        else:
            if plan is None:
                ids = (eids if eids.dtype == mx.uint32 else eids.astype(mx.uint32)).reshape(-1)
                plan_arr = fk._make_moe_plan_only_kernel(side.fids, plan_cap=256, n_experts=128)(
                    inputs=[ids, side.exp_fid, fk._u32(ns)],
                    grid=(128, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(513,)],
                    output_dtypes=[mx.uint32],
                )[0]
            elif plan.dtype != mx.uint32 or plan.size not in (129, 513) or ns > plan.size // 2:
                raise ValueError("invalid expert plan for this block")
            else:
                plan_arr = plan
            p0_off, p1_off = 1 + plan_arr.size // 2, 0
        ntg = fk._moe_row_blocks(side.m_rows, side.n_cols, sg, rps, lpr)
        kernel = _grouped_wide_kernel(side.n_cols, active_fids, scalar_fids, rps, sg, lpr, max_c)
        tail = [(x if x_raw is None else x_raw).reshape(-1), *side._nv_args] if 7 in active_fids else []
        return kernel(
            inputs=[
                x.reshape(-1),
                side.codes,
                side.scales,
                side._kern_fid,
                side.exp_code_off,
                side.exp_scale_off,
                side._lut_args[-1],
                plan_arr,
                fk._u32(side.m_rows, x_div, ntg, p0_off, p1_off),
                *tail,
            ],
            grid=(ntg * sg * 32, ns, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(ns, side.m_rows)],
            output_dtypes=[mx.float32],
        )[0]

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

    Chunks blocks wider than 8 tokens into 8-token tiles to prevent severe register
    spilling in the per-token accumulator/activation arrays on base M5."""
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    if fk._is_m4():
        raise ValueError("expected M5 dispatch geometry")
    if T > 8:
        x = x_rot_f16.reshape(stage.n_mats, T, stage.n)
        return mx.concatenate(
            [
                lut_rows(stage, mx.contiguous(x[:, i : i + 8]), min(8, T - i))
                for i in range(0, T, 8)
            ],
            axis=0,
        )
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
