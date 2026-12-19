"""Fast zero-RHT ALU-unpacked Inkling-2-Mini runtime (`FastModel`).

Loads repacked weights from `fast_repack.py` (`.local/weights_fast/`) and executes
the full 48-visit looped Inkling-2-Mini architecture with ZERO Hadamard rotations
in attention, MoE, or LM head:
  - `lm_mix` checkpoints: single-launch mixed LM2_gs64 (`uint2` + 2 KB constant
    `kLM2_BYTE[256]`) / LM3_gs128 (`packed_uint3` + 256 B `kLM3_PAIR[64]`) MoE
    kernels (`sg=4, rps=2`), dispatched per work unit via `exp_meta`, with identical
    FP32 reduction order between `T=1` (`c1`) and grouped `c1..c8`; `T > 32`
    prefill runs as 32-token grouped slices.
  - `q3` checkpoints: custom grouped `c1..c8` pure-ALU Q3 Metal MoE kernel
    (`packed_uint3` + `fma(float4, sc, bi)`, `sg=8, rps=4`), with identical FP32 dot
    + shuffle reduction order across `T=1` and `T=2..32` (plus single-launch fused
    router+plan for homogeneous experts and `mx.gather_qmm` for `T > 32` prefill).
  - Row-exact `half4`-FMA ("hacc") dense kernels for Q4 / Q3 (`qkv`, `o`) and LM2: one
    shared per-row dot (`_emit_hacc_fn`) so `T=1` and `T=2..32` agree to the bit; a
    1-launch fused split-input QKV kernel; `mx.quantized_matmul` for `T > 32` prefill.
  - `lm_head`: legacy canonical Q4 slab, or v3 tiered Q4_gs128 / Q3_gs128 / LM2_gs64 slabs
    in frequency order, with a 1-launch LM head + argmax kernel and shortlist extraction.
  - Speculative verify (`2 <= T <= 32`) conv kernels that emit `hist[1, 3+T, C]` directly
    as `Inkling2Cache._spec_conv_full` (no concatenate on commit).
  - Exact `exact.matvec` for routers & message gates, and `inkbench.attention`
    for bit-exact linear and tree SDPA at `2 <= T <= 32`.
  - 1-launch `qkv_rel_prep_sliding_fused`, 1-launch `gated_sigmoid_f16`,
    1-launch `softcapped_swiglu_f16`, and 1-launch `moe_wsum_sconv4_res_fused`.
  - Full `PackedModel` API compatibility (`forward_argmax`, `forward_all_argmax`,
    `_forward_core_fast`, `make_cache`, `embed`, `lm_head` + lazy draft shortlist
    cache compatible with `shortlist.build`, `m5_decode`, and `DSparkDrafterMLX`).
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import LOCAL, attention, exact


def _ensure_upstream() -> None:
    upstream = str(LOCAL / "upstream")
    if upstream not in sys.path:
        sys.path.insert(0, upstream)


# ----------------------------------------------------------------------------- Pure-ALU Metal Kernels


def _emit_q3_32_extract(ha, ind: str, c_val: int, use_arr: bool, g_shift: int) -> None:
    """Emit pure-ALU 3-bit affine dequant + FP32 dot for 32 weights (3 uint32 words)."""
    ha(f"{ind}const uint3 ww = uint3(*(const device packed_uint3*)(w_row + c * 3u));")
    ha(f"{ind}const uint w0 = ww.x, w1 = ww.y, w2 = ww.z;")
    ha(f"{ind}const float sc = (float)s_row[c >> {g_shift}u];")
    ha(f"{ind}const float bi = (float)b_row[c >> {g_shift}u];")
    for q in range(8):
        ex = []
        for j in range(4):
            k = q * 4 + j
            wi, off = divmod(k * 3, 32)
            if off + 3 <= 32:
                ex.append(f"float((w{wi} >> {off}u) & 7u)")
            else:
                ex.append(
                    f"float(((w{wi} >> {off}u) | (w{wi + 1} << {32 - off}u)) & 7u)"
                )
        ha(f"{ind}{{ const float4 vf = fma(float4({', '.join(ex)}), sc, bi);")
        for b in range(c_val):
            if use_arr:
                ha(f"{ind}  acc{b}[r] += dot(vf, xf{b}[{q}]);")
            else:
                ha(
                    f"{ind}  acc{b} += dot(vf, float4(*(const device half4*)(xp{b} + col0 + {q * 4}u)));"
                )
        ha(f"{ind}}}")


def _q3_geometry(n: int, gs: int, rps: int, sg: int) -> tuple[int, int, int, int, int, int, int, int, int]:
    if n % 32 != 0 or gs % 32 != 0:
        raise ValueError(f"Q3 ALU kernel requires n ({n}) and gs ({gs}) divisible by 32")
    g_ratio = gs // 32
    if g_ratio < 1 or (g_ratio & (g_ratio - 1)) != 0:
        raise ValueError(f"gs/32 must be a power of 2, got gs={gs}")
    chunks32 = n // 32
    lpr = math.gcd(chunks32, 8)  # 8 for n=2304 (72/8=9 iters), 4 for n=1152 (36/4=9 iters)
    if lpr < 1 or (lpr & (lpr - 1)) != 0:
        raise ValueError(f"lpr={lpr} must be a power of 2 for n={n}")
    iters = chunks32 // lpr
    groups_per_simd = 32 // lpr
    shift_lane = int(round(math.log2(lpr)))
    mask_lane = lpr - 1
    wpr = (n * 3) // 32
    spr = n // gs
    g_shift = int(round(math.log2(g_ratio)))
    rows_per_tg = sg * groups_per_simd * rps
    return lpr, iters, groups_per_simd, shift_lane, mask_lane, wpr, spr, g_shift, rows_per_tg


def _emit_q3_c_fn(ha, n: int, lpr: int, iters: int, wpr: int, spr: int, g_shift: int, rps: int, c_val: int) -> None:
    def x_ptr_expr(s: str) -> str:
        return (
            f"x + (ulong)((x_div == 1u) ? {s} : ((x_div == 8u) ? ({s} >> 3) : ({s} / x_div))) * {n}u"
        )

    if c_val <= 4:
        inner = (rps // 2) if (c_val >= 2 and rps >= 4) else rps
        passes = rps // inner
        ha(
            f"inline void q3_c{c_val}("
            "const device half* x, const device uint* ew, const device half* es, const device half* eb, "
            "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint p0, uint hl) {"
        )
        for b in range(c_val):
            ha(
                f"    const uint s{b} = (p0 >> {b * 8}u) & 0xFFu; "
                f"const device half* xp{b} = {x_ptr_expr(f's{b}')};"
            )
        ha(f"    for (uint pp = 0; pp < {passes}u; pp++) {{ const uint rb0 = r0 + pp * {inner}u;")
        for b in range(c_val):
            ha(
                f"        float acc{b}[{inner}]; for (uint r = 0; r < {inner}u; r++) acc{b}[r] = 0.0f;"
            )
        ha(
            f"        for (uint it = 0; it < {iters}u; it++) {{ const uint c = hl + {lpr}u * it, col0 = c * 32u;"
        )
        for b in range(c_val):
            ha(f"            float4 xf{b}[8];")
            for q in range(8):
                ha(
                    f"            xf{b}[{q}] = float4(*(const device half4*)(xp{b} + col0 + {q * 4}u));"
                )
        ha(
            f"            #pragma unroll\n            for (uint r = 0; r < {inner}u; r++) {{ const uint row = min(rb0 + r, m_rows - 1u);"
        )
        ha(f"                const device uint* w_row = ew + (ulong)row * {wpr}u;")
        ha(f"                const device half* s_row = es + (ulong)row * {spr}u;")
        ha(f"                const device half* b_row = eb + (ulong)row * {spr}u;")
        _emit_q3_32_extract(ha, "                ", c_val, True, g_shift)
        ha("            } }")
        ha(f"        #pragma unroll\n        for (uint r = 0; r < {inner}u; r++) {{")
        for b in range(c_val):
            ha(f"            float sv{b} = acc{b}[r];")
            st = lpr // 2
            while st >= 1:
                ha(f"            sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
                st //= 2
            ha(
                f"            if (hl == 0u && rb0 + r < m_rows) y[(ulong)s{b} * y_stride + rb0 + r] = sv{b};"
            )
        ha("        } } }")
    else:
        ha(
            f"inline void q3_c{c_val}("
            "const device half* x, const device uint* ew, const device half* es, const device half* eb, "
            "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint p0, uint p1, uint hl) {"
        )
        for b in range(c_val):
            sp = "p0" if b < 4 else "p1"
            ha(
                f"    const uint s{b} = ({sp} >> {(b & 3) * 8}u) & 0xFFu; "
                f"const device half* xp{b} = {x_ptr_expr(f's{b}')};"
            )
        ha("    for (uint r = 0; r < RPS; r++) { const uint row = min(r0 + r, m_rows - 1u);")
        for b in range(c_val):
            ha(f"        float acc{b} = 0.0f;")
        ha(
            f"        const device uint* w_row = ew + (ulong)row * {wpr}u; "
            f"const device half* s_row = es + (ulong)row * {spr}u; "
            f"const device half* b_row = eb + (ulong)row * {spr}u;"
        )
        ha(
            f"        #pragma clang loop unroll(disable)\n        for (uint it = 0; it < {iters}u; it++) {{ const uint c = hl + {lpr}u * it, col0 = c * 32u;"
        )
        _emit_q3_32_extract(ha, "            ", c_val, False, g_shift)
        ha("        }")
        for b in range(c_val):
            ha(f"        float sv{b} = acc{b};")
            st = lpr // 2
            while st >= 1:
                ha(f"        sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
                st //= 2
            ha(
                f"        if (hl == 0u && r0 + r < m_rows) y[(ulong)s{b} * y_stride + r0 + r] = sv{b};"
            )
        ha("    } }")


@lru_cache(maxsize=16)
def make_t1_alu_q3_kernel(n: int, gs: int = 128, rps: int = 4, sg: int = 8):
    """Direct T=1 (8-slot) pure-ALU Q3 Metal MoE kernel calling exact `q3_c1` (zero planner launch)."""
    import mlx.core as mx

    lpr, iters, groups_per_simd, shift_lane, mask_lane, wpr, spr, g_shift, rows_per_tg = _q3_geometry(
        n, gs, rps, sg
    )
    header = [f"#define SG {sg}u\n#define RPS {rps}u\n"]
    _emit_q3_c_fn(header.append, n, lpr, iters, wpr, spr, g_shift, rps, 1)
    lines = [
        "const uint tg = threadgroup_position_in_grid.x, u = threadgroup_position_in_grid.y;",
        f"const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, hw = lane >> {shift_lane}u, hl = lane & {mask_lane}u;",
        "const uint m_rows = meta[0], x_div = meta[1];",
        "const uint eid = expert_ids[u];",
        f"const uint r0 = ((tg * SG + simd) * {groups_per_simd}u + hw) * RPS;",
        "if (r0 >= m_rows) return;",
        "if (eid == 0xFFFFFFFFu) {",
        "    if (hl == 0u) {",
        "        for (uint r = 0; r < RPS; r++) { if (r0 + r < m_rows) y[(ulong)u * m_rows + r0 + r] = 0.0f; }",
        "    }",
        "    return;",
        "}",
        f"const device uint* ew = wq + (ulong)eid * m_rows * {wpr}u;",
        f"const device half* es = sc + (ulong)eid * m_rows * {spr}u;",
        f"const device half* eb = bi + (ulong)eid * m_rows * {spr}u;",
        "q3_c1(x, ew, es, eb, y, r0, m_rows, m_rows, x_div, u, hl);",
    ]
    kern = mx.fast.metal_kernel(
        name=f"ink_alu_q3_t1_n{n}_gs{gs}_r{rps}_s{sg}_l{lpr}",
        input_names=["x", "wq", "sc", "bi", "expert_ids", "meta"],
        output_names=["y"],
        header="\n".join(header),
        source="\n".join(lines),
    )
    return kern, rows_per_tg


@lru_cache(maxsize=16)
def make_grouped_alu_q3_kernel(n: int, gs: int = 128, rps: int = 4, sg: int = 8, max_c: int = 8):
    """Custom grouped `c1..c8` pure-ALU Q3 Metal MoE kernel (identical FP32 reduction order to T=1)."""
    import mlx.core as mx

    lpr, iters, groups_per_simd, shift_lane, mask_lane, wpr, spr, g_shift, rows_per_tg = _q3_geometry(
        n, gs, rps, sg
    )
    header = [f"#define SG {sg}u\n#define RPS {rps}u\n"]
    ha = header.append
    for c_val in range(1, max_c + 1):
        _emit_q3_c_fn(ha, n, lpr, iters, wpr, spr, g_shift, rps, c_val)

    lines = [
        "const uint tg = threadgroup_position_in_grid.x, u = threadgroup_position_in_grid.y;",
        "if (u >= plan[0]) return;",
        f"const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, hw = lane >> {shift_lane}u, hl = lane & {mask_lane}u;",
        "const uint m_rows = meta[0], x_div = meta[1], p0_off = meta[2], p1_off = meta[3];",
        "const uint ec = plan[1u + u], eid = ec & 0xFFu, cnt = ec >> 8u, p0 = plan[p0_off + u];",
        "const uint p1 = p1_off ? plan[p1_off + u] : 0u;",
        f"const uint r0 = ((tg * SG + simd) * {groups_per_simd}u + hw) * RPS;",
        "if (r0 < m_rows) {",
        f"    const device uint* ew = wq + (ulong)eid * m_rows * {wpr}u;",
        f"    const device half* es = sc + (ulong)eid * m_rows * {spr}u;",
        f"    const device half* eb = bi + (ulong)eid * m_rows * {spr}u;",
    ]
    for cv in range(1, max_c + 1):
        kw = "if" if cv == 1 else ("else" if cv == max_c else "else if")
        cond = f" (cnt == {cv}u)" if cv < max_c else ""
        p_args = "p0, hl" if cv <= 4 else "p0, p1, hl"
        lines.append(
            f"    {kw}{cond} q3_c{cv}(x, ew, es, eb, y, r0, m_rows, m_rows, x_div, {p_args});"
        )
    lines.append("}")
    kern = mx.fast.metal_kernel(
        name=f"ink_alu_q3_grp_n{n}_gs{gs}_r{rps}_s{sg}_l{lpr}_c{max_c}",
        input_names=["x", "wq", "sc", "bi", "plan", "meta"],
        output_names=["y"],
        header="\n".join(header),
        source="\n".join(lines),
    )
    return kern, rows_per_tg


# ----------------------------------------------------------------------------- Lloyd-Max LM2/LM3 Mixed MoE Kernels


def _half_lit(v: float) -> str:
    """Exact fp16 literal (the value the kernel actually multiplies by)."""
    return f"{float(np.float16(v))!r}h"


@lru_cache(maxsize=1)
def lm_tables_header() -> str:
    """`constant half4 kLM2_BYTE[256]` (2 KB) + `constant half2 kLM3_PAIR[64]` (256 B)."""
    from .fast_repack import lm2_byte_table, lm3_pair_table

    lm2 = ",\n  ".join(
        "half4(" + ", ".join(_half_lit(v) for v in row) + ")" for row in lm2_byte_table()
    )
    lm3 = ",\n  ".join(
        "half2(" + ", ".join(_half_lit(v) for v in row) + ")" for row in lm3_pair_table()
    )
    return (
        f"constant half4 kLM2_BYTE[256] = {{\n  {lm2}\n}};\n"
        f"constant half2 kLM3_PAIR[64] = {{\n  {lm3}\n}};\n"
    )


def _lm_vexprs(codec: str) -> tuple[list[str], list[str]]:
    """(prologue lines, 8 `float4` weight expressions) for one 32-weight LM2/LM3 chunk."""
    if codec == "lm2":
        pro = [
            "const uint2 ww = *(const device uint2*)(w_row + c * 2u);",
            "const uchar4 b0 = as_type<uchar4>(ww.x), b1 = as_type<uchar4>(ww.y);",
        ]
        bytes_ = ("b0.x", "b0.y", "b0.z", "b0.w", "b1.x", "b1.y", "b1.z", "b1.w")
        return pro, [f"float4(kLM2_BYTE[{b}])" for b in bytes_]
    pro = [
        "const uint3 ww = uint3(*(const device packed_uint3*)(w_row + c * 3u));",
        "const uint w0 = ww.x, w1 = ww.y, w2 = ww.z;",
    ]
    vex = []
    for q in range(8):
        pairs = []
        for p in range(2):
            bit0 = (q * 4 + 2 * p) * 3
            wi, off = divmod(bit0, 32)
            if off + 6 <= 32:
                idx = f"((w{wi} >> {off}u) & 63u)" if off > 0 else f"(w{wi} & 63u)"
            else:
                idx = f"(((w{wi} >> {off}u) | (w{wi + 1} << {32 - off}u)) & 63u)"
            pairs.append(f"kLM3_PAIR[{idx}]")
        vex.append(f"float4(half4({pairs[0]}, {pairs[1]}))")
    return pro, vex


def _emit_lm_32(ha, ind: str, codec: str, c_val: int, use_arr: bool, g_shift: int, r_idx: str) -> None:
    """One 32-weight chunk: 8 `dot`s into per-token `s_loc`, then ONE `fma(s_loc, sc_f, acc)`.

    The per-token op sequence is identical for every `c_val` and for hoisted vs.
    streamed `x`, so `c1` (T=1) and `c2..c8` (grouped) reduce bit-identically.
    """
    pro, vex = _lm_vexprs(codec)
    for line in pro:
        ha(f"{ind}{line}")
    ha(f"{ind}const float sc_f = (float)s_row[c >> {g_shift}u];")
    for b in range(c_val):
        ha(f"{ind}float s_loc{b} = 0.0f;")
    for q in range(8):
        ha(f"{ind}{{ const float4 vf = {vex[q]};")
        for b in range(c_val):
            if use_arr:
                ha(f"{ind}  s_loc{b} += dot(vf, xf{b}[{q}]);")
            else:
                ha(f"{ind}  s_loc{b} += dot(vf, float4(*(const device half4*)(xp{b} + col0 + {q * 4}u)));")
        ha(f"{ind}}}")
    for b in range(c_val):
        if use_arr:
            ha(f"{ind}acc{b}[{r_idx}] = fma(s_loc{b}, sc_f, acc{b}[{r_idx}]);")
        else:
            ha(f"{ind}acc{b} = fma(s_loc{b}, sc_f, acc{b});")


def _lm_geometry(n: int, gs: int, bits: int, rps: int, sg: int):
    lpr, iters, gps, shift_lane, mask_lane, _, spr, g_shift, rows_per_tg = _q3_geometry(n, gs, rps, sg)
    return lpr, iters, gps, shift_lane, mask_lane, (n * bits) // 32, spr, g_shift, rows_per_tg


def _emit_lm_c_fn(ha, codec: str, n: int, lpr: int, iters: int, wpr: int, spr: int, g_shift: int, rps: int, c_val: int) -> None:
    """Emit `{codec}_c{c_val}` (LM2: `uint2` + `kLM2_BYTE`; LM3: `packed_uint3` + `kLM3_PAIR`)."""

    def x_ptr_expr(s: str) -> str:
        return (
            f"x + (ulong)((x_div == 1u) ? {s} : ((x_div == 8u) ? ({s} >> 3) : ({s} / x_div))) * {n}u"
        )

    def reduce_store(ind: str, b: int, src: str, row_expr: str) -> None:
        ha(f"{ind}float sv{b} = {src};")
        st = lpr // 2
        while st >= 1:
            ha(f"{ind}sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
            st //= 2
        ha(f"{ind}if (hl == 0u && {row_expr} < m_rows) y[(ulong)s{b} * y_stride + {row_expr}] = sv{b};")

    sig = (
        f"inline void {codec}_c{c_val}("
        "const device half* x, const device uint* ew, const device half* es, "
        "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint p0, "
    )
    if c_val <= 4:
        inner = (rps // 2) if (c_val >= 2 and rps >= 4) else rps
        passes = rps // inner
        ha(sig + "uint hl) {")
        for b in range(c_val):
            ha(f"    const uint s{b} = (p0 >> {b * 8}u) & 0xFFu; const device half* xp{b} = {x_ptr_expr(f's{b}')};")
        ha(f"    for (uint pp = 0; pp < {passes}u; pp++) {{ const uint rb0 = r0 + pp * {inner}u;")
        for b in range(c_val):
            ha(f"        float acc{b}[{inner}]; for (uint r = 0; r < {inner}u; r++) acc{b}[r] = 0.0f;")
        ha(f"        #pragma clang loop unroll(disable)\n        for (uint it = 0; it < {iters}u; it++) {{ const uint c = hl + {lpr}u * it, col0 = c * 32u;")
        for b in range(c_val):
            ha(f"            float4 xf{b}[8];")
            for q in range(8):
                ha(f"            xf{b}[{q}] = float4(*(const device half4*)(xp{b} + col0 + {q * 4}u));")
        ha(f"            #pragma unroll\n            for (uint r = 0; r < {inner}u; r++) {{ const uint row = min(rb0 + r, m_rows - 1u);")
        ha(f"                const device uint* w_row = ew + (ulong)row * {wpr}u;")
        ha(f"                const device half* s_row = es + (ulong)row * {spr}u;")
        _emit_lm_32(ha, "                ", codec, c_val, True, g_shift, "r")
        ha("            } }")
        ha(f"        #pragma unroll\n        for (uint r = 0; r < {inner}u; r++) {{")
        for b in range(c_val):
            reduce_store("            ", b, f"acc{b}[r]", "rb0 + r")
        ha("        } } }")
    else:
        ha(sig + "uint p1, uint hl) {")
        for b in range(c_val):
            sp = "p0" if b < 4 else "p1"
            ha(f"    const uint s{b} = ({sp} >> {(b & 3) * 8}u) & 0xFFu; const device half* xp{b} = {x_ptr_expr(f's{b}')};")
        ha(f"    for (uint r = 0; r < {rps}u; r++) {{ const uint row = min(r0 + r, m_rows - 1u);")
        for b in range(c_val):
            ha(f"        float acc{b} = 0.0f;")
        ha(f"        const device uint* w_row = ew + (ulong)row * {wpr}u; const device half* s_row = es + (ulong)row * {spr}u;")
        ha(f"        #pragma clang loop unroll(disable)\n        for (uint it = 0; it < {iters}u; it++) {{ const uint c = hl + {lpr}u * it, col0 = c * 32u;")
        _emit_lm_32(ha, "            ", codec, c_val, False, g_shift, "0")
        ha("        }")
        for b in range(c_val):
            reduce_store("        ", b, f"acc{b}", "r0 + r")
        ha("    } }")


def _lm_mix_prologue(n: int, lm2_gs: int, lm3_gs: int, rps: int, sg: int, max_c: int):
    g2 = _lm_geometry(n, lm2_gs, 2, rps, sg)
    g3 = _lm_geometry(n, lm3_gs, 3, rps, sg)
    lpr, iters, gps, shift_lane, mask_lane, wpr2, spr2, gsh2, rows_per_tg = g2
    _, _, _, _, _, wpr3, spr3, gsh3, _ = g3
    header = [lm_tables_header()]
    for c_val in range(1, max_c + 1):
        _emit_lm_c_fn(header.append, "lm2", n, lpr, iters, wpr2, spr2, gsh2, rps, c_val)
        _emit_lm_c_fn(header.append, "lm3", n, lpr, iters, wpr3, spr3, gsh3, rps, c_val)
    head = [
        f"const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, hw = lane >> {shift_lane}u, hl = lane & {mask_lane}u;",
        f"const uint r0 = ((tg * {sg}u + simd) * {gps}u + hw) * {rps}u;",
    ]

    def select(ind: str) -> list[str]:
        """Per-work-unit codec dispatch (uniform across the threadgroup: one expert per `u`)."""
        return [
            f"{ind}const uint meta_e = exp_meta[eid], is_lm3 = meta_e & 1u, loc = meta_e >> 1u;",
        ]

    return "\n".join(header), head, select, (wpr2, spr2, wpr3, spr3), rows_per_tg, lpr


@lru_cache(maxsize=16)
def make_t1_lm_mix_kernel(n: int, lm2_gs: int = 64, lm3_gs: int = 128, rps: int = 2, sg: int = 4):
    """Direct T=1 (8-slot) mixed LM2_gs64 / LM3_gs128 MoE kernel calling exact `lm{2,3}_c1`."""
    import mlx.core as mx

    header, head, select, (wpr2, spr2, wpr3, spr3), rows_per_tg, lpr = _lm_mix_prologue(
        n, lm2_gs, lm3_gs, rps, sg, 1
    )
    lines = [
        "const uint tg = threadgroup_position_in_grid.x, u = threadgroup_position_in_grid.y;",
        *head,
        "const uint m_rows = meta[0], x_div = meta[1];",
        "const uint eid = expert_ids[u];",
        "if (r0 >= m_rows) return;",
        "if (eid == 0xFFFFFFFFu) {",
        f"    if (hl == 0u) {{ for (uint r = 0; r < {rps}u; r++) {{ if (r0 + r < m_rows) y[(ulong)u * m_rows + r0 + r] = 0.0f; }} }}",
        "    return;",
        "}",
        *select(""),
        "if (is_lm3) {",
        f"    lm3_c1(x, lm3_wq + (ulong)loc * m_rows * {wpr3}u, lm3_sc + (ulong)loc * m_rows * {spr3}u, y, r0, m_rows, m_rows, x_div, u, hl);",
        "} else {",
        f"    lm2_c1(x, lm2_wq + (ulong)loc * m_rows * {wpr2}u, lm2_sc + (ulong)loc * m_rows * {spr2}u, y, r0, m_rows, m_rows, x_div, u, hl);",
        "}",
    ]
    kern = mx.fast.metal_kernel(
        name=f"ink_lm_mix_t1_n{n}_g{lm2_gs}_{lm3_gs}_r{rps}_s{sg}_l{lpr}",
        input_names=["x", "lm2_wq", "lm2_sc", "lm3_wq", "lm3_sc", "exp_meta", "expert_ids", "meta"],
        output_names=["y"],
        header=header,
        source="\n".join(lines),
    )
    return kern, rows_per_tg


@lru_cache(maxsize=16)
def make_grouped_lm_mix_kernel(
    n: int, lm2_gs: int = 64, lm3_gs: int = 128, rps: int = 2, sg: int = 4, max_c: int = 8
):
    """Grouped `c1..c8` mixed LM2/LM3 MoE kernel (bit-identical FP32 reduction order to T=1)."""
    import mlx.core as mx

    header, head, select, (wpr2, spr2, wpr3, spr3), rows_per_tg, lpr = _lm_mix_prologue(
        n, lm2_gs, lm3_gs, rps, sg, max_c
    )
    lines = [
        "const uint tg = threadgroup_position_in_grid.x, u = threadgroup_position_in_grid.y;",
        "if (u >= plan[0]) return;",
        *head,
        "const uint m_rows = meta[0], x_div = meta[1], p0_off = meta[2], p1_off = meta[3];",
        "const uint ec = plan[1u + u], eid = ec & 0xFFu, cnt = ec >> 8u, p0 = plan[p0_off + u];",
        "const uint p1 = p1_off ? plan[p1_off + u] : 0u;",
        "if (r0 < m_rows) {",
        *select("    "),
    ]
    for codec, kw0, wq_nm, sc_nm, wpr_c, spr_c in (
        ("lm3", "    if (is_lm3) {", "lm3_wq", "lm3_sc", wpr3, spr3),
        ("lm2", "    } else {", "lm2_wq", "lm2_sc", wpr2, spr2),
    ):
        lines.append(kw0)
        lines.append(f"        const device uint* ew = {wq_nm} + (ulong)loc * m_rows * {wpr_c}u;")
        lines.append(f"        const device half* es = {sc_nm} + (ulong)loc * m_rows * {spr_c}u;")
        for cv in range(1, max_c + 1):
            if max_c == 1:
                kw, cond = "", ""
            else:
                kw = "if" if cv == 1 else ("else" if cv == max_c else "else if")
                cond = f" (cnt == {cv}u)" if cv < max_c else ""
            p_args = "p0, hl" if cv <= 4 else "p0, p1, hl"
            lines.append(f"        {kw}{cond} {codec}_c{cv}(x, ew, es, y, r0, m_rows, m_rows, x_div, {p_args});")
    lines.append("    }")
    lines.append("}")
    kern = mx.fast.metal_kernel(
        name=f"ink_lm_mix_grp_n{n}_g{lm2_gs}_{lm3_gs}_r{rps}_s{sg}_l{lpr}_c{max_c}",
        input_names=["x", "lm2_wq", "lm2_sc", "lm3_wq", "lm3_sc", "exp_meta", "plan", "meta"],
        output_names=["y"],
        header=header,
        source="\n".join(lines),
    )
    return kern, rows_per_tg


@lru_cache(maxsize=4)
def _make_sigmoid_top8_plan_c8_kernel(plan_cap: int = 64):
    """Single-launch Router Top-8 + homogeneous `c8` work-unit plan for `2 <= T <= 32`.

    Because all 128 experts in `FastMoE` share one homogeneous format, ONE plan
    drives BOTH `gu` and `dn` with up to 8 slots per work unit (`pk0`, `pk1`).
    Phase 1 executes the exact same per-warp arithmetic as `sigmoid_top8_norm_fast`.
    """
    import mlx.core as mx

    src = f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint T = meta[0], n_slots = T * 8u;
    const float route_scale = cfg[0];

    threadgroup uint tg_eids[{plan_cap}];
    threadgroup uint tg_wsum[4];

    for (uint tok = simd; tok < T; tok += 8u) {{
        const device half* lp = logits + (ulong)tok * 128u;
        float s[4], b[4];
        #pragma unroll
        for (uint j = 0; j < 4u; j++) {{
            const uint e = lane + j * 32u;
            const float sc = 1.0f / (1.0f + metal::precise::exp(-(float)lp[e]));
            s[j] = sc;
            b[j] = sc + bias[e];
        }}
        uint top_e[8];
        float top_s[8];
        float sum_s = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {{
            float loc_b = b[0]; uint loc_j = 0u;
            if (b[1] > loc_b) {{ loc_b = b[1]; loc_j = 1u; }}
            if (b[2] > loc_b) {{ loc_b = b[2]; loc_j = 2u; }}
            if (b[3] > loc_b) {{ loc_b = b[3]; loc_j = 3u; }}
            const float g_max = simd_max(loc_b);
            const uint win_e = simd_min((loc_b == g_max) ? (lane + loc_j * 32u) : 999u);
            const uint win_lane = win_e & 31u, win_j = win_e >> 5;
            const float win_s = simd_broadcast(s[win_j], win_lane);
            if (lane == win_lane) b[win_j] = -1e30f;
            top_e[k] = win_e; top_s[k] = win_s; sum_s += win_s;
        }}
        if (lane < 8u) {{
            const float inv = route_scale / (sum_s + 1e-20f);
            tg_eids[tok * 8u + lane] = top_e[lane];
            eids_out[tok * 8u + lane] = top_e[lane];
            w_out[tok * 8u + lane] = top_s[lane] * inv;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_cnt = 0u, my_nu = 0u, pfx = 0u;
    if (tid < 128u) {{
        for (uint s = 0; s < n_slots; s++) my_cnt += (tg_eids[s] == tid);
        my_nu = (my_cnt + 7u) >> 3;
        pfx = simd_prefix_exclusive_sum(my_nu);
        const uint ws = simd_sum(my_nu);
        if (lane == 0u) tg_wsum[simd] = ws;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        plan[0] = tg_wsum[0] + tg_wsum[1] + tg_wsum[2] + tg_wsum[3];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u && my_cnt > 0u) {{
        uint dst = pfx;
        for (uint w = 0; w < simd; w++) dst += tg_wsum[w];
        uint pk0 = 0u, pk1 = 0u, count = 0u, rem = my_cnt;
        for (uint s = 0; s < n_slots; s++) {{
            if (tg_eids[s] != tid) continue;
            if (count < 4u) pk0 |= (s << (8u * count));
            else pk1 |= (s << (8u * (count - 4u)));
            count++;
            if (count == 8u || count == rem) {{
                plan[1u + dst] = tid | (count << 8u);
                plan[{1 + plan_cap}u + dst] = pk0;
                plan[{1 + 2 * plan_cap}u + dst] = pk1;
                dst++;
                rem -= count;
                count = 0u;
                pk0 = 0u;
                pk1 = 0u;
            }}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_sig_top8_plan_c8_pc{plan_cap}",
        input_names=["logits", "bias", "meta", "cfg"],
        output_names=["eids_out", "w_out", "plan"],
        source=src,
    )


def sigmoid_top8_norm_and_plan_c8(logits_f16, router_bias, route_scale: float):
    """Fused Router Top-8 + shared homogeneous `c8` plan for `2 <= T <= 32`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    T = int(logits_f16.shape[0])
    plan_cap = 64 if T <= 8 else 256
    plan_len = 1 + 3 * plan_cap
    eids, w_norm, plan = _make_sigmoid_top8_plan_c8_kernel(plan_cap)(
        inputs=[
            logits_f16.reshape(-1),
            router_bias.reshape(-1),
            fk._u32(T),
            fk._f32_arr(route_scale),
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T * 8,), (T * 8,), (plan_len,)],
        output_dtypes=[mx.uint32, mx.float32, mx.uint32],
    )
    return eids, w_norm, plan, plan_cap


@lru_cache(maxsize=2)
def _make_softcapped_swiglu_f16_kernel():
    """1-launch zero-RHT SoftcappedSwiGLU (`float32[n_slots, 2304] -> float16[n_slots, 1152]`)."""
    import mlx.core as mx

    src = """
    const uint idx = thread_position_in_threadgroup.x; // 0..287 (288 * float4 = 1152)
    const uint slot = threadgroup_position_in_grid.y;
    const device float4* gp = ((const device float4*)y_gu) + (ulong)slot * 576u;
    const float4 g = gp[idx];
    const float4 u = gp[idx + 288u];
    const float gc = caps[0], gi = caps[1], uc = caps[2], ui = caps[3];
    const float4 act = (metal::precise::tanh(g * gi) * gc)
                     * (1.0f / (1.0f + metal::precise::exp(-g)))
                     * (metal::precise::tanh(u * ui) * uc);
    ((device half4*)out)[(ulong)slot * 288u + idx] = half4(act);
    """
    return mx.fast.metal_kernel(
        name="ink_fast_swiglu_f16",
        input_names=["y_gu", "caps"],
        output_names=["out"],
        source=src,
    )


def softcapped_swiglu_f16(y_gu, gate_cap: float = 4.0, up_cap: float = 25.0):
    """Exact `softcap(g, 4.0) * sigmoid(g) * softcap(u, 25.0)` -> `float16[n_slots, 1152]`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    n_slots = int(y_gu.shape[0])
    caps = fk._f32_arr(gate_cap, 1.0 / gate_cap, up_cap, 1.0 / up_cap)
    return _make_softcapped_swiglu_f16_kernel()(
        inputs=[y_gu.reshape(-1), caps],
        grid=(288, n_slots, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(n_slots, 1152)],
        output_dtypes=[mx.float16],
    )[0]


# ---------------------------------------------------------------------------
# Prefill-only (T > 32) LM2 / LM3 MoE on M5 neural accelerators.
#
# The grouped `c1..c8` ALU kernels already run the MoE near the FP32 ALU peak
# (~1.4 TFLOPS on the 8-core M5 Air), so an FP32 `simdgroup_matrix` tile cannot
# beat them; Metal 4 `matmul2d` FP16 x FP16 -> FP32 on the GPU neural
# accelerators can. Decode / verify (T <= 32) never reaches these kernels, so
# the bit-exact reduction order there stays untouched. Prefill buckets every
# (token, slot) assignment of the chunk by expert; each threadgroup stages a
# 128-row tile of exact FP16 codebook levels per 32-wide K step ONCE and
# multiplies it against up to `MMA_UNIT` assignments.
# ---------------------------------------------------------------------------

MMA_UNIT = 32  # assignments per work unit (two 16-row matmul2d tiles)
NAX_ROWS = 128  # output rows per threadgroup (4 simdgroups x 32)
MMA_MIN_T = 64  # FastMoE dispatches the tiled path for 64 <= T <= 256


def mma_max_units(ns: int, unit: int = MMA_UNIT, n_experts: int = 128) -> int:
    """Upper bound of `sum_e ceil(c_e / unit)` over `ns` assignments."""
    return min(ns, n_experts + (ns + unit - 1) // unit)


@lru_cache(maxsize=4)
def _make_expert_bucket_plan_kernel(unit: int = MMA_UNIT, max_ns: int = 2048):
    """1-threadgroup expert bucketing: slots sorted by (expert, slot) + work units.

    Outputs `plan = [n_units, eid[MU], start[MU], cnt[MU]]` and `sorted_slots[ns]`
    (slot indices of expert `e` contiguous, ascending: deterministic)."""
    import mlx.core as mx

    src = f"""
    const uint e = thread_position_in_threadgroup.x;   // one thread per expert
    const uint ns = meta[0], MU = meta[1];
    threadgroup uint tg_eids[{max_ns}];
    threadgroup uint tg_cnt[128];
    threadgroup uint tg_off[128];
    threadgroup uint tg_uoff[128];
    for (uint s = e; s < ns; s += 128u) tg_eids[s] = eids[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = 0;
    for (uint s = 0; s < ns; s++) c += (tg_eids[s] == e) ? 1u : 0u;
    tg_cnt[e] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0u) {{
        uint a = 0, b = 0;
        for (uint i = 0; i < 128u; i++) {{
            tg_off[i] = a; tg_uoff[i] = b;
            a += tg_cnt[i]; b += (tg_cnt[i] + {unit - 1}u) / {unit}u;
        }}
        plan[0] = b;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint w = tg_off[e];
    for (uint s = 0; s < ns; s++) {{
        if (tg_eids[s] == e) {{ sorted_slots[w] = s; w++; }}
    }}
    uint uo = tg_uoff[e];
    for (uint k = 0; k < c; k += {unit}u) {{
        plan[1u + uo] = e;
        plan[1u + MU + uo] = tg_off[e] + k;
        plan[1u + 2u * MU + uo] = min({unit}u, c - k);
        uo++;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_expert_bucket_plan_u{unit}_n{max_ns}",
        input_names=["eids", "meta"],
        output_names=["plan", "sorted_slots"],
        source=src,
    )


def expert_bucket_plan(eids_flat, unit: int = MMA_UNIT):
    """`(plan, sorted_slots, max_units)` for `eids_flat[ns]` (ns <= 2048)."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    ns = int(eids_flat.shape[0])
    if ns > 2048:
        raise ValueError(f"expert_bucket_plan supports up to 2048 assignments, got {ns}")
    mu = mma_max_units(ns, unit)
    plan, sorted_slots = _make_expert_bucket_plan_kernel(unit)(
        inputs=[eids_flat.reshape(-1), fk._u32(ns, mu)],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1 + 3 * mu,), (ns,)],
        output_dtypes=[mx.uint32, mx.uint32],
        init_value=0,
    )
    return plan, sorted_slots, mu


def nax_available() -> bool:
    """M5-class GPUs (Apple GPU family 17+) expose Metal 4 `matmul2d` neural accelerators."""
    import re

    import mlx.core as mx

    try:
        arch = str(mx.device_info().get("architecture", ""))
    except Exception:  # pragma: no cover - no Metal device
        return False
    hit = re.match(r"applegpu_g(\d+)", arch)
    return bool(hit) and int(hit.group(1)) >= 17


_NAX_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
// Lane -> (col, row) of the first element of a 16x16 cooperative-tensor fragment;
// element i*4+j sits at (row + 8*i, col + j) (same layout as MLX steel NAX).
inline short2 nax_coord(ushort lane) {
    const short qid = lane >> 2;
    return short2{(short)(((qid & 2) | (lane & 1)) * 4), (short)((qid & 4) | ((lane >> 1) & 3))};
}
"""


def _nax_level_lines(codec: str) -> list[str]:
    """Thread writes the 32 FP16 codebook levels of row `r`, chunk `c` into `B_tg` (no scale)."""
    if codec == "lm2":
        out = [
            "const uint2 ww = *(const device uint2*)(w_row + c * 2u);",
            "const uchar4 b0 = as_type<uchar4>(ww.x), b1 = as_type<uchar4>(ww.y);",
            "threadgroup half4* bp = (threadgroup half4*)(B_tg + r * BS);",
        ]
        for q, b in enumerate(("b0.x", "b0.y", "b0.z", "b0.w", "b1.x", "b1.y", "b1.z", "b1.w")):
            out.append(f"bp[{q}] = kLM2_BYTE[{b}];")
        return out
    out = [
        "const device uint* wp = w_row + c * 3u;",
        "const uint w0 = wp[0], w1 = wp[1], w2 = wp[2];",
        "threadgroup half4* bp = (threadgroup half4*)(B_tg + r * BS);",
    ]
    for q in range(8):
        pairs = []
        for p in range(2):
            bit0 = (q * 4 + 2 * p) * 3
            wi, off = divmod(bit0, 32)
            if off + 6 <= 32:
                idx = f"((w{wi} >> {off}u) & 63u)" if off > 0 else f"(w{wi} & 63u)"
            else:
                idx = f"(((w{wi} >> {off}u) | (w{wi + 1} << {32 - off}u)) & 63u)"
            pairs.append(f"kLM3_PAIR[{idx}]")
        out.append(f"bp[{q}] = half4({pairs[0]}, {pairs[1]});")
    return out


@lru_cache(maxsize=8)
def make_nax_lm_mix_kernel(n: int, lm2_gs: int = 64, lm3_gs: int = 128):
    """Prefill-only mixed LM2/LM3 grouped MoE side on M5 neural accelerators.

    Grid `(ceil(m / 128) * 128, max_units, 1)`, threadgroup 128 (4 simdgroups,
    each 32 output rows x up to 32 assignments). Per 32-wide K chunk the
    threadgroup stages FP16 activations and the exact FP16 codebook levels of
    128 weight rows, runs `matmul2d(16, 32, 16)` into a per-scale-group FP32
    accumulator, and folds each closed group in with its FP32 row scale:
    `y[slot, row] = sum_g sc[row, g] * sum_{k in g} level[row, k] * x[slot / x_div, k]`."""
    import mlx.core as mx

    if n % 128 != 0 or lm2_gs not in (32, 64, 128) or lm3_gs not in (32, 64, 128):
        raise ValueError("make_nax_lm_mix_kernel: n % 128 == 0 and gs in {32, 64, 128}")
    wpr2, spr2 = n // 16, n // lm2_gs
    wpr3, spr3 = (3 * n) // 32, n // lm3_gs
    gch2, gch3 = lm2_gs // 32, lm3_gs // 32
    header = lm_tables_header() + _NAX_HEADER
    lines = [
        "const uint tid = thread_position_in_threadgroup.x;",
        "const uint sg = simdgroup_index_in_threadgroup;",
        "const ushort lane = thread_index_in_simdgroup;",
        "const uint rb = threadgroup_position_in_grid.x, u = threadgroup_position_in_grid.y;",
        "if (u >= plan[0]) return;",
        "const uint m_rows = meta[0], x_div = meta[1], MU = meta[2];",
        "const uint eid = plan[1u + u], start = plan[1u + MU + u], cnt = plan[1u + 2u * MU + u];",
        "const uint meta_e = exp_meta[eid], is_lm3 = meta_e & 1u, loc = meta_e >> 1u;",
        f"const uint row0 = rb * {NAX_ROWS}u;",
        "const bool two = cnt > 16u;",
        "constexpr uint AS = 40u, BS = 40u;",
        f"threadgroup half A_tg[{MMA_UNIT} * 40];",
        f"threadgroup half B_tg[{NAX_ROWS} * 40];",
        # A loader: thread -> (assignment a_ld, 8 columns at k8).
        "const uint a_ld = tid >> 2, k8 = (tid & 3u) * 8u;",
        "const bool a_ok = a_ld < cnt;",
        "uint a_src = 0u;",
        "if (a_ok) { const uint s = sorted_slots[start + a_ld]; a_src = (x_div == 8u) ? (s >> 3) : (s / x_div); }",
        f"const device half* xa = x + (ulong)a_src * {n}u + k8;",
        # B loader: thread -> weight row r (all 32 levels of the chunk).
        "const uint r = tid;",
        "const uint wrow = min(row0 + r, m_rows - 1u);",
        f"const device uint* w_row = is_lm3 ? (lm3_wq + ((ulong)loc * m_rows + wrow) * {wpr3}u)"
        f" : (lm2_wq + ((ulong)loc * m_rows + wrow) * {wpr2}u);",
        f"const uint gch = is_lm3 ? {gch3}u : {gch2}u;",
        f"const uint spr = is_lm3 ? {spr3}u : {spr2}u;",
        "const device half* sc_base = is_lm3 ? lm3_sc : lm2_sc;",
        # This lane's 8 output rows (cols of the 16x32 C tile) and their scale rows.
        "const short2 cc = nax_coord(lane);",
        "const device half* s_rows[8];",
        "for (short j = 0; j < 4; j++) {",
        "    const uint n0 = min(row0 + sg * 32u + cc.x + j, m_rows - 1u);",
        "    const uint n1 = min(row0 + sg * 32u + 16u + cc.x + j, m_rows - 1u);",
        "    s_rows[j] = sc_base + ((ulong)loc * m_rows + n0) * spr;",
        "    s_rows[4 + j] = sc_base + ((ulong)loc * m_rows + n1) * spr;",
        "}",
        "constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,",
        "    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);",
        "mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;",
        "auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();",
        "auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();",
        "auto t0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();",
        "auto t1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();",
        "float acc0[16], acc1[16];",
        "for (short i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; }",
        "#pragma clang loop unroll(disable)",
        f"for (uint c = 0; c < {n // 32}u; c++) {{",
        "    {",
        "        half4 v0 = half4(0.0h), v1 = half4(0.0h);",
        "        if (a_ok) { v0 = *(const device half4*)(xa + c * 32u); v1 = *(const device half4*)(xa + c * 32u + 4u); }",
        "        *(threadgroup half4*)(A_tg + a_ld * AS + k8) = v0;",
        "        *(threadgroup half4*)(A_tg + a_ld * AS + k8 + 4u) = v1;",
        "    }",
        "    if (is_lm3) {",
        *("        " + ln for ln in _nax_level_lines("lm3")),
        "    } else {",
        *("        " + ln for ln in _nax_level_lines("lm2")),
        "    }",
        "    threadgroup_barrier(mem_flags::mem_threadgroup);",
        "    if (c % gch == 0u) {",
        "        for (short i = 0; i < 16; i++) { t0[i] = 0.0f; t1[i] = 0.0f; }",
        "    }",
        "    #pragma unroll",
        "    for (uint ks = 0; ks < 2u; ks++) {",
        "        for (short i = 0; i < 2; i++) for (short j = 0; j < 4; j++) {",
        "            const uint k = ks * 16u + cc.y + 8 * i, nn = sg * 32u + cc.x + j;",
        "            ct_b[i * 4 + j] = B_tg[nn * BS + k];",
        "            ct_b[8 + i * 4 + j] = B_tg[(nn + 16u) * BS + k];",
        "        }",
        "        for (short i = 0; i < 2; i++) for (short j = 0; j < 4; j++)",
        "            ct_a[i * 4 + j] = A_tg[(cc.y + 8 * i) * AS + ks * 16u + cc.x + j];",
        "        op.run(ct_a, ct_b, t0);",
        "        if (two) {",
        "            for (short i = 0; i < 2; i++) for (short j = 0; j < 4; j++)",
        "                ct_a[i * 4 + j] = A_tg[(16 + cc.y + 8 * i) * AS + ks * 16u + cc.x + j];",
        "            op.run(ct_a, ct_b, t1);",
        "        }",
        "    }",
        "    if (c % gch == gch - 1u) {",
        "        const uint g = c / gch;",
        "        for (short j = 0; j < 4; j++) {",
        "            const float s0 = (float)s_rows[j][g], s1 = (float)s_rows[4 + j][g];",
        "            for (short i = 0; i < 2; i++) {",
        "                acc0[i * 4 + j] = fma(t0[i * 4 + j], s0, acc0[i * 4 + j]);",
        "                acc0[8 + i * 4 + j] = fma(t0[8 + i * 4 + j], s1, acc0[8 + i * 4 + j]);",
        "                acc1[i * 4 + j] = fma(t1[i * 4 + j], s0, acc1[i * 4 + j]);",
        "                acc1[8 + i * 4 + j] = fma(t1[8 + i * 4 + j], s1, acc1[8 + i * 4 + j]);",
        "            }",
        "        }",
        "    }",
        "    threadgroup_barrier(mem_flags::mem_threadgroup);",
        "}",
        # Scatter: lane element (i, j) of frag f is C[m = cc.y + 8i][n = 16f + cc.x + j].
        "for (short i = 0; i < 2; i++) {",
        "    const uint m0 = cc.y + 8 * i, m1 = 16u + cc.y + 8 * i;",
        "    const uint nb = row0 + sg * 32u + cc.x;",
        "    if (m0 < cnt) {",
        "        device float* yp = y + (ulong)sorted_slots[start + m0] * m_rows + nb;",
        "        for (short j = 0; j < 4; j++) {",
        "            if (nb + j < m_rows) yp[j] = acc0[i * 4 + j];",
        "            if (nb + 16u + j < m_rows) yp[16 + j] = acc0[8 + i * 4 + j];",
        "        }",
        "    }",
        "    if (m1 < cnt) {",
        "        device float* yp = y + (ulong)sorted_slots[start + m1] * m_rows + nb;",
        "        for (short j = 0; j < 4; j++) {",
        "            if (nb + j < m_rows) yp[j] = acc1[i * 4 + j];",
        "            if (nb + 16u + j < m_rows) yp[16 + j] = acc1[8 + i * 4 + j];",
        "        }",
        "    }",
        "}",
    ]
    return mx.fast.metal_kernel(
        name=f"ink_nax_lm_mix_n{n}_g{lm2_gs}_{lm3_gs}",
        input_names=["x", "lm2_wq", "lm2_sc", "lm3_wq", "lm3_sc", "exp_meta", "plan", "sorted_slots", "meta"],
        output_names=["y"],
        header=header,
        source="\n".join(lines),
    )

@lru_cache(maxsize=2)
def _make_gated_sigmoid_f16_kernel():
    """1-launch zero-RHT `attn_out * sigmoid(o_gate_raw)` -> `float16[T, 3072]`."""
    import mlx.core as mx

    src = """
    const uint idx = thread_position_in_grid.x; // 0..767 (768 * float4 = 3072)
    const uint t = threadgroup_position_in_grid.y;
    const ulong off = (ulong)t * 768u + idx;
    const float4 a = ((const device float4*)attn)[off];
    const float4 g = ((const device float4*)gate)[off];
    ((device half4*)out)[off] = half4(a * (1.0f / (1.0f + metal::precise::exp(-g))));
    """
    return mx.fast.metal_kernel(
        name="ink_fast_gated_sigmoid_3072_f16",
        input_names=["attn", "gate"],
        output_names=["out"],
        source=src,
    )


def gated_sigmoid_3072_f16(attn_out, o_gate_raw):
    """1-launch `attn_out * sigmoid(o_gate_raw)` -> `float16[T, 3072]`."""
    import mlx.core as mx

    T = int(attn_out.size) // 3072
    return _make_gated_sigmoid_f16_kernel()(
        inputs=[attn_out.reshape(-1), o_gate_raw.reshape(-1)],
        grid=(768, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 3072)],
        output_dtypes=[mx.float16],
    )[0]


def q4_dense_occupancy(t_blk: int) -> tuple[int, int]:
    """Adaptive `(sg, rps)` for the Q4 dense kernel: T<=2 -> (2,1), T<=4 -> (4,1), T<=8 -> (8,1)."""
    if t_blk <= 2:
        return 2, 1
    if t_blk <= 4:
        return 4, 1
    return 8, 1


def q3_dense_occupancy(t_blk: int) -> tuple[int, int]:
    """`(sg, rps)` for the Q3 dense kernel: `(4, 1)` for every `t_blk = 1..8` (measured fastest)."""
    return 4, 1


def lm2_dense_occupancy(t_blk: int) -> tuple[int, int]:
    """`(sg, rps)` for the LM2 dense kernel."""
    return 4, 1


_DENSE_OCCUPANCY = {"q4": q4_dense_occupancy, "q3": q3_dense_occupancy, "lm2": lm2_dense_occupancy}
_Q_CODEC = {3: "q3", 4: "q4"}
_HACC_WPR = {"q4": (1, 8), "q3": (3, 32), "lm2": (1, 16)}  # uint32 words/row = n * a // b

# Split-QKV row blocks of the fused [q | k | v | rel | o_gate] (8576-row) projection.
QKV_ROWS = 8576
K_ROWS = (3072, 4096)
V_ROWS = (4096, 5120)


def _hacc_geometry(codec: str, n: int, gs: int) -> tuple[int, int, int, int, int]:
    """`(lpr, iters, wpr, spr, g_shift)` for one row of a `half4`-FMA dense kernel."""
    if codec not in _HACC_WPR:
        raise ValueError(f"unknown dense codec {codec!r}")
    if n <= 0 or gs <= 0 or n % 32 != 0 or gs % 32 != 0:
        raise ValueError(f"{codec} dense kernel requires n ({n}) and gs ({gs}) divisible by 32")
    g_ratio = gs // 32
    if g_ratio & (g_ratio - 1):
        raise ValueError(f"gs/32 must be a power of 2, got gs={gs}")
    chunks32 = n // 32
    lpr = math.gcd(chunks32, 8)  # 8 for n=2304 (9 iters) and n=3072 (12 iters)
    a, b = _HACC_WPR[codec]
    return lpr, chunks32 // lpr, n * a // b, n // gs, int(round(math.log2(g_ratio)))


def _hacc_vexprs(codec: str, g_shift: int) -> tuple[list[str], list[str]]:
    """(prologue, 8 `half4` weight expressions) for the 32-weight chunk at index `c`."""
    if codec == "lm2":
        pro = [
            "const uint2 ww = *(const device uint2*)(w_row + c * 2u);",
            "const uchar4 b0 = as_type<uchar4>(ww.x), b1 = as_type<uchar4>(ww.y);",
            f"const half sc_h = s_row[c >> {g_shift}u];",
        ]
        bytes_ = ("b0.x", "b0.y", "b0.z", "b0.w", "b1.x", "b1.y", "b1.z", "b1.w")
        return pro, [f"kLM2_BYTE[{b}] * sc_h" for b in bytes_]
    affine = f"const half sc_h = s_row[c >> {g_shift}u], bi_h = b_row[c >> {g_shift}u];"
    vex = []
    if codec == "q4":
        pro = ["const uint4 ww = *(const device uint4*)(w_row + c * 4u);", affine]
        for q in range(8):
            comp, bsh = "xyzw"[q // 2], (q & 1) * 16
            nib = ", ".join(
                f"half((ww.{comp} >> {bsh + 4 * j}u) & 15u)" if bsh + 4 * j else f"half(ww.{comp} & 15u)"
                for j in range(4)
            )
            vex.append(f"fma(half4({nib}), sc_h, bi_h)")
        return pro, vex
    pro = [
        "const uint3 ww = uint3(*(const device packed_uint3*)(w_row + c * 3u));",
        "const uint w0 = ww.x, w1 = ww.y, w2 = ww.z;",
        affine,
    ]
    for q in range(8):
        ex = []
        for j in range(4):
            wi, off = divmod((q * 4 + j) * 3, 32)
            if off + 3 <= 32:
                ex.append(f"half((w{wi} >> {off}u) & 7u)")
            else:
                ex.append(f"half(((w{wi} >> {off}u) | (w{wi + 1} << {32 - off}u)) & 7u)")
        vex.append(f"fma(half4({', '.join(ex)}), sc_h, bi_h)")
    return pro, vex


def _emit_hacc_fn(ha, codec: str, n: int, gs: int, t_blk: int) -> str:
    """Emit `inline void {codec}_n{n}_g{gs}_hacc{t_blk}(w_row, s_row, b_row, x, hl, sv)`.

    THE single per-row dot used by every dense / split-QKV / LM-head-argmax kernel: per
    32-weight chunk, 8 `hs = fma(vh, xh, hs)` on a fresh `half4`, folded ONCE into FP32
    `acc += (hs.x + hs.y) + (hs.z + hs.w)`, then `simd_shuffle_xor` over the `lpr` lanes.
    Each token's op sequence is independent of `t_blk`, so `T=1` and `T=2..8` are bit-identical.
    """
    lpr, iters, _, _, g_shift = _hacc_geometry(codec, n, gs)
    name = f"{codec}_n{n}_g{gs}_hacc{t_blk}"
    ha(
        f"inline void {name}(const device uint* w_row, const device half* s_row, "
        "const device half* b_row, const device half* x, uint hl, thread float* sv) {"
    )
    for u in range(t_blk):
        ha(f"    float acc{u} = 0.0f;")
    ha("    #pragma clang loop unroll(disable)")
    ha(f"    for (uint it = 0; it < {iters}u; it++) {{ const uint c = hl + {lpr}u * it, col0 = c * 32u;")
    pro, vex = _hacc_vexprs(codec, g_shift)
    for line in pro:
        ha(f"        {line}")
    for u in range(t_blk):
        ha(f"        half4 hs{u} = half4(0.0h);")
    for q in range(8):
        ha(f"        {{ const half4 vh = {vex[q]};")
        for u in range(t_blk):
            ha(f"          hs{u} = fma(vh, *(const device half4*)(x + {u * n}u + col0 + {q * 4}u), hs{u});")
        ha("        }")
    for u in range(t_blk):
        ha(f"        acc{u} += (float(hs{u}.x) + float(hs{u}.y)) + (float(hs{u}.z) + float(hs{u}.w));")
    ha("    }")
    for u in range(t_blk):
        st = lpr // 2
        while st >= 1:
            ha(f"    acc{u} += simd_shuffle_xor(acc{u}, {st}u);")
            st //= 2
        ha(f"    sv[{u}] = acc{u};")
    ha("}")
    return name


def _lane_head(lpr: int) -> str:
    shift = int(round(math.log2(lpr)))
    return (
        "const uint tg = threadgroup_position_in_grid.x;\n"
        "const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, "
        f"hw = lane >> {shift}u, hl = lane & {lpr - 1}u;"
    )


def _w_args(codec: str, wq: str, sc: str, bi: str, row: str, wpr: int, spr: int) -> str:
    s_row = f"{sc} + (ulong)({row}) * {spr}u"
    b_row = s_row if codec == "lm2" else f"{bi} + (ulong)({row}) * {spr}u"
    return f"{wq} + (ulong)({row}) * {wpr}u, {s_row}, {b_row}"


@lru_cache(maxsize=64)
def _make_hacc_dense_kernel(codec: str, n: int, gs: int, t_blk: int, sg: int, rps: int, split_qkv: bool = False):
    """Row-exact `half4`-FMA dense matmul `x_f16[t_blk, n] @ W^T -> float32[t_blk, m]`.

    `split_qkv=True` reads `xk` for rows 3072..4095, `xv` for 4096..5119 and `xq` otherwise
    (contiguous row blocks -> no divergence inside a lane group), with the same per-row math.
    """
    import mlx.core as mx

    if not 1 <= t_blk <= 8:
        raise ValueError(f"t_blk must be in 1..8, got {t_blk}")
    lpr, _, wpr, spr, _ = _hacc_geometry(codec, n, gs)
    gps = 32 // lpr
    header = [lm_tables_header()] if codec == "lm2" else []
    fn = _emit_hacc_fn(header.append, codec, n, gs, t_blk)
    L = [
        _lane_head(lpr),
        "const uint m_rows = meta[0];",
        f"const uint r0 = ((tg * {sg}u + simd) * {gps}u + hw) * {rps}u;",
        "if (r0 >= m_rows) return;",
        f"for (uint r = 0; r < {rps}u; r++) {{ const uint row = r0 + r; if (row >= m_rows) break;",
    ]
    if split_qkv:
        L.append(
            f"    const device half* x = (row >= {K_ROWS[0]}u && row < {K_ROWS[1]}u) ? xk : "
            f"((row >= {V_ROWS[0]}u && row < {V_ROWS[1]}u) ? xv : xq);"
        )
    L += [
        f"    float sv[{t_blk}];",
        f"    {fn}({_w_args(codec, 'wq', 'sc', 'bi', 'row', wpr, spr)}, x, hl, sv);",
        f"    if (hl == 0u) {{ for (uint u = 0; u < {t_blk}u; u++) y[(ulong)u * m_rows + row] = sv[u]; }}",
        "}",
    ]
    x_names = ["xq", "xk", "xv"] if split_qkv else ["x"]
    w_names = ["wq", "sc"] if codec == "lm2" else ["wq", "sc", "bi"]
    kern = mx.fast.metal_kernel(
        name=f"ink_hacc_{codec}_n{n}_gs{gs}_t{t_blk}_r{rps}_s{sg}_sp{int(split_qkv)}",
        input_names=[*x_names, *w_names, "meta"],
        output_names=["y"],
        header="\n".join(header),
        source="\n".join(L),
    )
    return kern, sg * gps * rps


def _occupancy(codec: str, t_blk: int, sg: int | None, rps: int | None) -> tuple[int, int]:
    d_sg, d_rps = _DENSE_OCCUPANCY[codec](t_blk)
    return (d_sg if sg is None else int(sg)), (d_rps if rps is None else int(rps))


def make_alu_q4_dense_kernel(n: int, gs: int = 64, t_blk: int = 1, sg: int | None = None, rps: int | None = None):
    """Row-exact pure-ALU Q4 dense kernel (`half4`-FMA chunks; occupancy `q4_dense_occupancy`)."""
    return _make_hacc_dense_kernel("q4", n, gs, t_blk, *_occupancy("q4", t_blk, sg, rps))


def make_alu_q3_dense_kernel(n: int, gs: int = 128, t_blk: int = 1, sg: int | None = None, rps: int | None = None):
    """Row-exact pure-ALU Q3 (`packed_uint3`) dense kernel (`half4`-FMA chunks; `(4, 1)` occupancy)."""
    return _make_hacc_dense_kernel("q3", n, gs, t_blk, *_occupancy("q3", t_blk, sg, rps))


def make_alu_lm2_dense_kernel(n: int, gs: int = 64, t_blk: int = 1, sg: int = 4):
    """Row-exact zero-bias LM2 (`kLM2_BYTE[256]`) dense kernel (`half4`-FMA chunks)."""
    return _make_hacc_dense_kernel("lm2", n, gs, t_blk, int(sg), 1)


def make_fused_split_qkv_kernel(bits: int, n: int, gs: int, t_blk: int, sg: int | None = None):
    """1-launch split-input `[q | k | v | rel | o_gate]` kernel (bit-identical rows to the dense kernels)."""
    codec = _Q_CODEC[int(bits)]
    return _make_hacc_dense_kernel(codec, n, gs, t_blk, *_occupancy(codec, t_blk, sg, None), True)


def _run_hacc(codec: str, xs: list, weights: tuple, m: int, n: int, gs: int, split_qkv: bool = False):
    """Launch a dense `hacc` kernel over `T` rows of `xs` (float16 `[T, n]`), 8-token tiles."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    T = int(xs[0].shape[0])

    def blk(t0: int, tb: int):
        sg, rps = _DENSE_OCCUPANCY[codec](tb)
        kern, rpt = _make_hacc_dense_kernel(codec, n, gs, tb, sg, rps, split_qkv)
        part = xs if (t0 == 0 and tb == T) else [x[t0 : t0 + tb] for x in xs]
        return kern(
            inputs=[*(x.reshape(-1) for x in part), *weights, fk._u32(m)],
            grid=(((m + rpt - 1) // rpt) * sg * 32, 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(tb, m)],
            output_dtypes=[mx.float32],
        )[0]

    if T <= 8:
        return blk(0, T)
    return mx.concatenate([blk(t0, min(8, T - t0)) for t0 in range(0, T, 8)], axis=0)


def _as_f16_rows(x, n: int):
    import mlx.core as mx

    x2 = x.reshape(-1, n)
    return x2 if x2.dtype == mx.float16 else x2.astype(mx.float16)


def hacc_ok(bits: int, n: int, gs: int, T: int) -> bool:
    """Whether the row-exact `hacc` dense kernels handle this `(bits, n, gs, T)`."""
    g = gs // 32 if gs > 0 and gs % 32 == 0 else 0
    return int(bits) in _Q_CODEC and 1 <= T <= 32 and n > 0 and n % 32 == 0 and g > 0 and not g & (g - 1)


def lm2_linear_f32(x, wq, sc, *, gs: int = 64):
    """Row-exact LM2 linear `x[T, n] @ W_lm2^T -> float32[T, m]` (any `T`, 8-token tiles)."""
    n = int(x.shape[-1])
    return _run_hacc("lm2", [_as_f16_rows(x, n)], (wq, sc), int(wq.shape[0]), n, gs)


def fused_split_qkv_f32(q_in, k_in, v_in, wq, sc, bi, *, bits: int, gs: int):
    """1-launch split-input QKV projection -> `float32[T, 8576]` (`T <= 32`, 8-token tiles)."""
    n = int(q_in.shape[-1])
    m = int(wq.shape[0])
    if m != QKV_ROWS:
        raise ValueError(f"fused split QKV requires {QKV_ROWS} rows, got {m}")
    xs = [_as_f16_rows(a, n) for a in (q_in, k_in, v_in)]
    return _run_hacc(_Q_CODEC[int(bits)], xs, (wq, sc, bi), m, n, gs, split_qkv=True)


def qlinear_f32(
    x_f32,
    wq,
    sc,
    bi,
    *,
    bits: int = 4,
    gs: int = 64,
    exact_rows: bool = False,
):
    """Execute zero-RHT quantized linear `x[T, n] @ W^T -> float32[T, m]`.

    `exact_rows` with Q3/Q4 and `T <= 32` uses the row-exact `hacc` kernels; prefill and
    other formats use `mx.quantized_matmul`.
    """
    import mlx.core as mx

    n = int(x_f32.shape[-1])
    x_f16 = _as_f16_rows(x_f32, n)
    T = int(x_f16.shape[0])

    if exact_rows and hacc_ok(bits, n, gs, T):
        return _run_hacc(_Q_CODEC[int(bits)], [x_f16], (wq, sc, bi), int(wq.shape[0]), n, gs)

    return mx.quantized_matmul(
        x_f16,
        wq,
        sc,
        bi,
        transpose=True,
        group_size=gs,
        bits=bits,
    ).astype(mx.float32)


@lru_cache(maxsize=32)
def make_fused_lmhead_argmax_kernel(tiers: tuple[tuple[str, int], ...], n: int, t_blk: int, sg: int = 4):
    """1-launch LM head + per-threadgroup argmax over `len(tiers)` contiguous row slabs.

    `tiers` is `((codec, gs), ...)` in row order (legacy: one Q4/Q3 slab; tiered:
    `(("q4", 128), ("q3", 128), ("lm2", 64))`). Inputs: `x`, then per tier `t{i}_wq,
    t{i}_sc[, t{i}_bi]`, then `meta = [V, ntg, end_0, ..., end_{k-2}]`. Every row runs the
    exact `hacc` dot of the dense kernels; each threadgroup writes its max and the LOWEST
    row index reaching it to `out_v/out_i[t_blk, ntg]` (so a final `mx.argmax` over
    threadgroups reproduces `mx.argmax` lowest-index tie-breaking).
    """
    import mlx.core as mx

    if not tiers or not 1 <= t_blk <= 8:
        raise ValueError("need >= 1 tier and 1 <= t_blk <= 8")
    geos = [_hacc_geometry(c, n, g) for c, g in tiers]
    lpr = geos[0][0]
    gps = 32 // lpr
    header = [lm_tables_header()] if any(c == "lm2" for c, _ in tiers) else []
    fns = [_emit_hacc_fn(header.append, c, n, g, t_blk) for c, g in tiers]
    L = [
        _lane_head(lpr),
        "const uint V = meta[0], ntg = meta[1];",
        f"const uint row = (tg * {sg}u + simd) * {gps}u + hw;",
        f"float sv[{t_blk}];",
        f"for (uint u = 0; u < {t_blk}u; u++) sv[u] = -INFINITY;",
    ]
    names = ["x"]
    k = len(tiers)
    for i, ((codec, _), fn, geo) in enumerate(zip(tiers, fns, geos)):
        nm = [f"t{i}_wq", f"t{i}_sc"] + ([] if codec == "lm2" else [f"t{i}_bi"])
        names += nm
        hi = "V" if i == k - 1 else f"meta[{2 + i}]"
        lo = "0u" if i == 0 else f"meta[{1 + i}]"
        kw = "if" if i == 0 else "} else if"
        L.append(f"{kw} (row < {hi}) {{")
        L.append(f"    {fn}({_w_args(codec, nm[0], nm[1], nm[-1], f'(row - {lo})', geo[2], geo[3])}, x, hl, sv);")
    L.append("}")
    L += [
        "const bool valid = row < V;",
        f"threadgroup float tg_v[{t_blk * sg}];",
        f"threadgroup uint tg_i[{t_blk * sg}];",
    ]
    for u in range(t_blk):
        L += [
            f"{{ const float v = valid ? sv[{u}] : -INFINITY; const float mv = simd_max(v);",
            "  const uint mi = simd_min((valid && v == mv) ? row : 0xFFFFFFFFu);",
            f"  if (lane == 0u) {{ tg_v[{u * sg}u + simd] = mv; tg_i[{u * sg}u + simd] = mi; }} }}",
        ]
    L += [
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        f"if (simd == 0u && lane < {t_blk}u) {{",
        f"    const uint b = lane * {sg}u;",
        "    float best = tg_v[b]; uint bi_ = tg_i[b];",
        f"    for (uint s = 1u; s < {sg}u; s++) {{ if (tg_v[b + s] > best) {{ best = tg_v[b + s]; bi_ = tg_i[b + s]; }} }}",
        "    out_v[(ulong)lane * ntg + tg] = best;",
        "    out_i[(ulong)lane * ntg + tg] = bi_;",
        "}",
    ]
    tag = "_".join(f"{c}{g}" for c, g in tiers)
    kern = mx.fast.metal_kernel(
        name=f"ink_lmhead_argmax_{tag}_n{n}_t{t_blk}_s{sg}",
        input_names=[*names, "meta"],
        output_names=["out_v", "out_i"],
        header="\n".join(header),
        source="\n".join(L),
    )
    return kern, sg * gps


# ----------------------------------------------------------------------------- Zero-Copy Conv History Kernels
#
# Speculative-verify variants of the upstream conv kernels (`fast_kernels.py`): the conv /
# clip / norm arithmetic is copied verbatim, but instead of `new_prev[1, 3, C]` each writes
# `hist[1, 3 + T, C] = concat(prev, raw_x)`, which `Inkling2Cache.commit_{spec,tree}_verify`
# consume as `_spec_conv_full` (`need = 3`) with no extra concatenate.


def _hist_store(pairs: list[tuple[str, str, str]], C: str, t: str, ch: str) -> str:
    """`hist[3 + t] = raw[t]` per pair `(hist, prev, raw_expr(t))`, plus `hist[0..2] = prev` at `t == 0`."""
    rows = [f"{h}[(ulong)(3u + {t}) * {C} + {ch}] = {raw};" for h, _, raw in pairs]
    prevs = [f"{h}[(ulong)j * {C} + {ch}] = {p}[(ulong)j * {C} + {ch}];" for h, p, _ in pairs]
    return "\n".join(rows) + f"\nif ({t} == 0u) {{ for (uint j = 0; j < 3u; j++) {{ " + " ".join(prevs) + " } }"


_KV_CONV_STATIC = """
        float k_acc = {k_t};
        for (uint k = 0; k < 4u; k++) {{
            const int idx = {lag};
            const float v = (idx >= 0) ? {k_idx} : k_prev[(ulong)(idx + 3) * 1024u + ch];
            k_acc += v * k_w[(ulong)k * 1024u + ch];
        }}
        k_acc *= INV_SQRT5;
        float kss = simd_sum(k_acc * k_acc);
        if (lane == 0u) red[simd] = kss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float k_norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
        kv_out[((ulong)h * T + t) * 128u + tid] = (half)(k_acc * min(qk_thresh / (k_norm + 1e-6f), 1.0f));

        float v_acc = {v_t};
        for (uint k = 0; k < 4u; k++) {{
            const int idx = {lag};
            const float v = (idx >= 0) ? {v_idx} : v_prev[(ulong)(idx + 3) * 1024u + ch];
            v_acc += v * v_w[(ulong)k * 1024u + ch];
        }}
        v_acc *= INV_SQRT5;
        float vss = simd_sum(v_acc * v_acc);
        if (lane == 0u) red_v[simd] = vss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float v_ir = metal::precise::rsqrt((red_v[0] + red_v[1] + red_v[2] + red_v[3]) * (1.0f / 128.0f) + 1e-6f);
        kv_out[v_off + ((ulong)h * T + t) * 128u + tid] = (half)(v_acc * v_ir);
"""


def _static_lag(tree_mode: bool) -> str:
    return "tree_lag[t * 4u + k]" if tree_mode else "((int)t + (int)k - 3)"


@lru_cache(maxsize=4)
def _make_qkv_rel_prep_sliding_hist_kernel(tree_mode: bool):
    import mlx.core as mx

    yk = lambda t: f"y_qkv[(ulong){t} * 8576u + 3072u + ch]"  # noqa: E731
    yv = lambda t: f"y_qkv[(ulong){t} * 8576u + 4096u + ch]"  # noqa: E731
    conv = _KV_CONV_STATIC.format(
        k_t=yk("t"), v_t=yv("t"), k_idx=yk("idx"), v_idx=yv("idx"), lag=_static_lag(tree_mode)
    )
    hist = _hist_store([("k_hist", "k_prev", yk("t")), ("v_hist", "v_prev", yv("t"))], "1024u", "t", "ch")
    src = f"""
    const uint ht = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint T = meta[0];
    const float qk_thresh = cfg[0], r_thresh = cfg[1];
    threadgroup float red[4], red_v[4];

    if (ht < 24u * T) {{
        const uint t = ht / 24u;
        const uint h = ht - t * 24u;
        const device float* row = y_qkv + (ulong)t * 8576u;
        const float qv = row[h * 128u + tid] * q_scale[h * 128u + tid];
        float ss = simd_sum(qv * qv);
        if (lane == 0u) red[simd] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
        q_out[((ulong)t * 24u + h) * 128u + tid] = qv * min(qk_thresh / (q_norm + 1e-6f), 1.0f);

        if (tid < 16u) {{
            const float rv = row[5120u + h * 16u + tid] * rel_scale[h * 16u + tid];
            float rs = rv * rv;
            rs += simd_shuffle_xor(rs, 8u); rs += simd_shuffle_xor(rs, 4u); rs += simd_shuffle_xor(rs, 2u); rs += simd_shuffle_xor(rs, 1u);
            rel_out[((ulong)t * 24u + h) * 16u + tid] = rv * min(r_thresh / (metal::precise::sqrt(rs) + 1e-6f), 1.0f);
        }}
    }} else {{
        const uint ht2 = ht - 24u * T;
        const uint t = ht2 / 8u;
        const uint h = ht2 - t * 8u;
        const uint ch = h * 128u + tid;
        constexpr float INV_SQRT5 = 0.4472135954999579f;
        const ulong v_off = (ulong)8u * T * 128u;
{conv}
{hist}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_qkv_rel_prep_sl_hist_tr{int(tree_mode)}",
        input_names=["y_qkv", "q_scale", "rel_scale", "k_prev", "k_w", "v_prev", "v_w", "meta", "cfg"]
        + (["tree_lag"] if tree_mode else []),
        output_names=["q_out", "rel_out", "kv_out", "k_hist", "v_hist"],
        source=src,
    )


def qkv_rel_prep_sliding_hist(
    y_qkv, q_scale, rel_scale, k_prev, k_w, v_prev, v_w, T: int, qk_thresh: float, rel_thresh: float, tree_lag=None
):
    """`qkv_rel_prep_sliding_fused` -> `(q, rel_st, kv_f16, k_hist[1, 3+T, 1024], v_hist[1, 3+T, 1024])`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    ins = [
        y_qkv.reshape(-1), q_scale.reshape(-1), rel_scale.reshape(-1),
        k_prev.reshape(-1), k_w.reshape(-1), v_prev.reshape(-1), v_w.reshape(-1),
        fk._u32(T), fk._f32_arr(qk_thresh, rel_thresh),
    ]
    if tree_lag is not None:
        ins.append(tree_lag)
    return _make_qkv_rel_prep_sliding_hist_kernel(tree_lag is not None)(
        inputs=ins,
        grid=(128, 32 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 24, 128), (T, 24, 16), (2, 8, T, 128), (1, 3 + T, 1024), (1, 3 + T, 1024)],
        output_dtypes=[mx.float32, mx.float32, mx.float16, mx.float32, mx.float32],
    )


_KV_PRELUDE = """
    const uint ht = threadgroup_position_in_grid.y;
    const uint t = ht / 8u;
    const uint h = ht - t * 8u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint T = meta[0];
    const uint ch = h * 128u + tid;
    const float qk_thresh = cfg[0];
    const ulong v_off = (ulong)8u * T * 128u;
"""


def _kv_raw_hist() -> str:
    raw = lambda nm: f"{nm}_raw[(ulong)t * 1024u + ch]"  # noqa: E731
    return _hist_store([("k_hist", "k_prev", raw("k")), ("v_hist", "v_prev", raw("v"))], "1024u", "t", "ch")


@lru_cache(maxsize=4)
def _make_kv_sconv4_norm_hist_kernel(tree_mode: bool):
    import mlx.core as mx

    conv = _KV_CONV_STATIC.format(
        k_t="k_raw[(ulong)t * 1024u + ch]",
        v_t="v_raw[(ulong)t * 1024u + ch]",
        k_idx="k_raw[(ulong)idx * 1024u + ch]",
        v_idx="v_raw[(ulong)idx * 1024u + ch]",
        lag=_static_lag(tree_mode),
    )
    src = (
        _KV_PRELUDE
        + "    constexpr float INV_SQRT5 = 0.4472135954999579f;\n"
        + "    threadgroup float red[4], red_v[4];\n"
        + conv
        + _kv_raw_hist()
    )
    return mx.fast.metal_kernel(
        name=f"ink_kv_sconv4_norm_hist_tr{int(tree_mode)}",
        input_names=["k_prev", "k_raw", "k_w", "v_prev", "v_raw", "v_w", "meta", "cfg"]
        + (["tree_lag"] if tree_mode else []),
        output_names=["kv_out", "k_hist", "v_hist"],
        source=src,
    )


def kv_sconv4_norm_hist(k_prev, k_raw, k_w, v_prev, v_raw, v_w, T: int, qk_thresh: float, tree_lag=None):
    """`kv_sconv4_norm_fused` -> `(kv_f16, k_hist[1, 3+T, 1024], v_hist[1, 3+T, 1024])`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    ins = [k_prev.reshape(-1), k_raw.reshape(-1), k_w.reshape(-1), v_prev.reshape(-1), v_raw.reshape(-1),
           v_w.reshape(-1), fk._u32(T), fk._f32_arr(qk_thresh)]
    if tree_lag is not None:
        ins.append(tree_lag)
    return _make_kv_sconv4_norm_hist_kernel(tree_lag is not None)(
        inputs=ins,
        grid=(128, 8 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(2, 8, T, 128), (1, 3 + T, 1024), (1, 3 + T, 1024)],
        output_dtypes=[mx.float16, mx.float32, mx.float32],
    )


@lru_cache(maxsize=4)
def _make_kv_dyn_sconv4_norm_hist_kernel(tree_mode: bool):
    import mlx.core as mx

    lag_expr = "tree_lag[t * 4u + (3u - lag)]" if tree_mode else "((int)t - (int)lag)"
    src = _KV_PRELUDE + f"""
    constexpr float INV_3 = 0.3333333333333333f;
    const uint d = tid;

    const device float2* kin2 = (const device float2*)(k_in + (ulong)t * 2304u);
    const device float2* vin2 = (const device float2*)(v_in + (ulong)t * 2304u);
    float2 ki_reg[9], vi_reg[9];
    #pragma unroll
    for (uint i = 0; i < 9u; i++) {{
        const uint idx = d + i * 128u;
        ki_reg[i] = kin2[idx];
        vi_reg[i] = vin2[idx];
    }}
    threadgroup float tg_dk[4][4], tg_dv[4][4];
    #pragma unroll
    for (uint lag = 0; lag < 4u; lag++) {{
        const device half2* kpw = (const device half2*)(k_pr + (ulong)(h * 4u + lag) * 2304u);
        const device half2* vpw = (const device half2*)(v_pr + (ulong)(h * 4u + lag) * 2304u);
        float kd = 0.0f, vd = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 9u; i++) {{
            const uint idx = d + i * 128u;
            kd += dot(ki_reg[i], float2(kpw[idx]));
            vd += dot(vi_reg[i], float2(vpw[idx]));
        }}
        kd = simd_sum(kd);
        vd = simd_sum(vd);
        if (lane == 0u) {{ tg_dk[lag][simd] = kd; tg_dv[lag][simd] = vd; }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dk[4], dv[4];
    #pragma unroll
    for (uint lag = 0; lag < 4u; lag++) {{
        dk[lag] = tg_dk[lag][0] + tg_dk[lag][1] + tg_dk[lag][2] + tg_dk[lag][3];
        dv[lag] = tg_dv[lag][0] + tg_dv[lag][1] + tg_dv[lag][2] + tg_dv[lag][3];
    }}

    float k_acc = k_raw[(ulong)t * 1024u + ch];
    #pragma unroll
    for (uint lag = 0; lag < 4u; lag++) {{
        const int idx = {lag_expr};
        const float v = (idx >= 0) ? k_raw[(ulong)idx * 1024u + ch] : k_prev[(ulong)(idx + 3) * 1024u + ch];
        k_acc += v * (k_st[(ulong)lag * 1024u + ch] + dk[lag]);
    }}
    k_acc *= INV_3;
    threadgroup float red_k[4], red_v[4];
    float kss = simd_sum(k_acc * k_acc);
    if (lane == 0u) red_k[simd] = kss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float k_norm = metal::precise::sqrt(red_k[0] + red_k[1] + red_k[2] + red_k[3]);
    kv_out[((ulong)h * T + t) * 128u + d] = (half)(k_acc * min(qk_thresh / (k_norm + 1e-6f), 1.0f));

    float v_acc = v_raw[(ulong)t * 1024u + ch];
    #pragma unroll
    for (uint lag = 0; lag < 4u; lag++) {{
        const int idx = {lag_expr};
        const float v = (idx >= 0) ? v_raw[(ulong)idx * 1024u + ch] : v_prev[(ulong)(idx + 3) * 1024u + ch];
        v_acc += v * (v_st[(ulong)lag * 1024u + ch] + dv[lag]);
    }}
    v_acc *= INV_3;
    float vss = simd_sum(v_acc * v_acc);
    if (lane == 0u) red_v[simd] = vss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v_ir = metal::precise::rsqrt((red_v[0] + red_v[1] + red_v[2] + red_v[3]) * (1.0f / 128.0f) + 1e-6f);
    kv_out[v_off + ((ulong)h * T + t) * 128u + d] = (half)(v_acc * v_ir);
""" + _kv_raw_hist()
    return mx.fast.metal_kernel(
        name=f"ink_kv_dyn_sconv4_hist_tr{int(tree_mode)}",
        input_names=["k_prev", "k_raw", "k_in", "k_st", "k_pr", "v_prev", "v_raw", "v_in", "v_st", "v_pr", "meta", "cfg"]
        + (["tree_lag"] if tree_mode else []),
        output_names=["kv_out", "k_hist", "v_hist"],
        source=src,
    )


def kv_dyn_sconv4_norm_hist(
    k_prev, k_raw, k_in, k_st, k_pr_f16, v_prev, v_raw, v_in, v_st, v_pr_f16, T: int, qk_thresh: float, tree_lag=None
):
    """`kv_dyn_sconv4_norm_fused` -> `(kv_f16, k_hist[1, 3+T, 1024], v_hist[1, 3+T, 1024])`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    ins = [
        k_prev.reshape(-1), k_raw.reshape(-1), k_in.reshape(-1), k_st.reshape(-1), k_pr_f16.reshape(-1),
        v_prev.reshape(-1), v_raw.reshape(-1), v_in.reshape(-1), v_st.reshape(-1), v_pr_f16.reshape(-1),
        fk._u32(T), fk._f32_arr(qk_thresh),
    ]
    if tree_lag is not None:
        ins.append(tree_lag)
    return _make_kv_dyn_sconv4_norm_hist_kernel(tree_lag is not None)(
        inputs=ins,
        grid=(128, 8 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(2, 8, T, 128), (1, 3 + T, 1024), (1, 3 + T, 1024)],
        output_dtypes=[mx.float16, mx.float32, mx.float32],
    )


@lru_cache(maxsize=8)
def _make_short_conv4_res_hist_kernel(with_res: bool, tree_mode: bool):
    import mlx.core as mx

    add_res = " + res[(ulong)t * C + c]" if with_res else ""
    hist = _hist_store([("hist", "prev", "x[(ulong)t * C + c]")], "C", "t", "c")
    src = f"""
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint C = meta[0], T = meta[1];
    if (c >= C) return;
    float acc = x[(ulong)t * C + c];
    for (uint k = 0; k < 4u; k++) {{
        const int idx = {_static_lag(tree_mode)};
        const float v = (idx >= 0) ? x[(ulong)idx * C + c] : prev[(ulong)(idx + 3) * C + c];
        acc += v * w[(ulong)k * C + c];
    }}
    out[(ulong)t * C + c] = acc * 0.4472135954999579f{add_res};
{hist}
    """
    return mx.fast.metal_kernel(
        name=f"ink_sconv4_hist_r{int(with_res)}_tr{int(tree_mode)}",
        input_names=(["prev", "x", "w", "res", "meta"] if with_res else ["prev", "x", "w", "meta"])
        + (["tree_lag"] if tree_mode else []),
        output_names=["out", "hist"],
        source=src,
    )


def short_conv4_res_hist(prev, x, w, T: int, C: int, residual=None, tree_lag=None):
    """`short_conv4_res_fused` -> `(out[T, C], hist[1, 3+T, C])`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    ins = [prev.reshape(-1), x.reshape(-1), w.reshape(-1)]
    if residual is not None:
        ins.append(residual.reshape(-1))
    ins.append(fk._u32(C, T))
    if tree_lag is not None:
        ins.append(tree_lag)
    return _make_short_conv4_res_hist_kernel(residual is not None, tree_lag is not None)(
        inputs=ins,
        grid=(((C + 255) // 256) * 256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, C), (1, 3 + T, C)],
        output_dtypes=[mx.float32, mx.float32],
    )


@lru_cache(maxsize=4)
def _make_moe_wsum_sconv4_res_hist_kernel(tree_mode: bool):
    """Per-channel serial MoE weighted sum + short_conv4 + residual (upstream `T <= 16` / tree math)."""
    import mlx.core as mx

    if tree_mode:
        init = "float h_loc[35];\n        h_loc[0] = p0; h_loc[1] = p1; h_loc[2] = p2;"
        conv = """h_loc[3u + t] = s;
            const float v0 = h_loc[tree_lag[t * 4u + 0u] + 3];
            const float v1 = h_loc[tree_lag[t * 4u + 1u] + 3];
            const float v2 = h_loc[tree_lag[t * 4u + 2u] + 3];
            const float conv_out = (v0 * w0 + v1 * w1 + v2 * w2 + s * w3 + s) * INV_SQRT5;"""
        shift = ""
    else:
        init = ""
        conv = "const float conv_out = (p0 * w0 + p1 * w1 + p2 * w2 + s * w3 + s) * INV_SQRT5;"
        shift = "p0 = p1; p1 = p2; p2 = s;"
    src = f"""
        const uint c = thread_position_in_grid.x;
        const uint T = meta[0];
        if (c >= 2304u) return;
        float p0 = prev[c], p1 = prev[2304u + c], p2 = prev[4608u + c];
        hist[c] = p0; hist[2304u + c] = p1; hist[4608u + c] = p2;
        {init}
        const float w0 = conv_w[c], w1 = conv_w[2304u + c], w2 = conv_w[4608u + c], w3 = conv_w[6912u + c];
        constexpr float INV_SQRT5 = 0.4472135954999579f;
        for (uint t = 0; t < T; t++) {{
            const ulong base_slot = (ulong)t * 8u;
            float s = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; k++) {{
                const float wk = w_norm[base_slot + k];
                if (wk != 0.0f) s += y_dn[(base_slot + k) * 2304u + c] * wk;
            }}
            {conv}
            hist[(ulong)(3u + t) * 2304u + c] = s;
            out[(ulong)t * 2304u + c] = residual[(ulong)t * 2304u + c] + conv_out;
            {shift}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_moe_wsum_sconv4_res_hist_tr{int(tree_mode)}",
        input_names=["y_dn", "w_norm", "prev", "conv_w", "residual", "meta"] + (["tree_lag"] if tree_mode else []),
        output_names=["out", "hist"],
        source=src,
    )


@lru_cache(maxsize=2)
def _make_moe_wsum_sconv4_res_tiled_hist_kernel(chunk_t: int = 16):
    """float4-tiled variant (upstream linear `T > 16` math) writing `hist[1, 3+T, 2304]`."""
    import mlx.core as mx

    src = f"""
    const uint c4 = thread_position_in_grid.x;
    const uint blk = threadgroup_position_in_grid.y;
    const uint T = meta[0];
    if (c4 >= 576u) return;
    const uint t0 = blk * {chunk_t}u;
    if (t0 >= T) return;
    const uint t1 = min(T, t0 + {chunk_t}u);

    const device float4* y4 = (const device float4*)y_dn;
    const device float4* pv4 = (const device float4*)prev;
    const device float4* cw4 = (const device float4*)conv_w;
    const device float4* res4 = (const device float4*)residual;
    device float4* out4 = (device float4*)out;
    device float4* hist4 = (device float4*)hist;

    float4 p0, p1, p2;
    if (t0 == 0u) {{
        p0 = pv4[c4]; p1 = pv4[576u + c4]; p2 = pv4[1152u + c4];
        hist4[c4] = p0; hist4[576u + c4] = p1; hist4[1152u + c4] = p2;
    }} else {{
        float4 pre[3];
        #pragma unroll
        for (uint j = 0; j < 3u; j++) {{
            const int pt = (int)t0 - 3 + (int)j;
            if (pt < 0) {{
                pre[j] = pv4[(ulong)(pt + 3) * 576u + c4];
            }} else {{
                const ulong bs = (ulong)pt * 8u;
                float4 s = float4(0.0f);
                #pragma unroll
                for (uint k = 0; k < 8u; k++) {{
                    const float wk = w_norm[bs + k];
                    if (wk != 0.0f) s += y4[(bs + k) * 576u + c4] * wk;
                }}
                pre[j] = s;
            }}
        }}
        p0 = pre[0]; p1 = pre[1]; p2 = pre[2];
    }}
    const float4 w0 = cw4[c4], w1 = cw4[576u + c4], w2 = cw4[1152u + c4], w3 = cw4[1728u + c4];
    constexpr float INV_SQRT5 = 0.4472135954999579f;
    for (uint t = t0; t < t1; t++) {{
        const ulong bs = (ulong)t * 8u;
        float4 s = float4(0.0f);
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {{
            const float wk = w_norm[bs + k];
            if (wk != 0.0f) s += y4[(bs + k) * 576u + c4] * wk;
        }}
        const float4 conv_out = (p0 * w0 + p1 * w1 + p2 * w2 + s * w3 + s) * INV_SQRT5;
        hist4[(ulong)(3u + t) * 576u + c4] = s;
        out4[(ulong)t * 576u + c4] = res4[(ulong)t * 576u + c4] + conv_out;
        p0 = p1; p1 = p2; p2 = s;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_moe_wsum_sconv4_res_tiled_hist_c{chunk_t}",
        input_names=["y_dn", "w_norm", "prev", "conv_w", "residual", "meta"],
        output_names=["out", "hist"],
        source=src,
    )


def moe_wsum_sconv4_res_hist(y_dn, w_norm, prev, conv_w, residual, T: int, tree_lag=None):
    """`moe_wsum_sconv4_res_fused` -> `(out[T, 2304], hist[1, 3+T, 2304])` for `T <= 32`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    if T > 32:
        raise ValueError(f"moe_wsum_sconv4_res_hist supports T <= 32, got {T}")
    ins = [y_dn.reshape(-1), w_norm.reshape(-1), prev.reshape(-1), conv_w.reshape(-1), residual.reshape(-1), fk._u32(T)]
    shapes = dict(output_shapes=[(T, 2304), (1, 3 + T, 2304)], output_dtypes=[mx.float32, mx.float32])
    if T > 16 and tree_lag is None:
        return _make_moe_wsum_sconv4_res_tiled_hist_kernel(16)(
            inputs=ins, grid=(576, (T + 15) // 16, 1), threadgroup=(64, 1, 1), **shapes
        )
    if tree_lag is not None:
        ins.append(tree_lag)
    return _make_moe_wsum_sconv4_res_hist_kernel(tree_lag is not None)(
        inputs=ins, grid=(2304, 1, 1), threadgroup=(64, 1, 1), **shapes
    )


def _set_conv_hist(cache, slot: int, ci: int, hist, T: int) -> None:
    """Record `hist[1, 3+T, C]` as the verify conv history and its last 3 rows as the live state."""
    cache._spec_conv_full[slot][ci] = hist
    cache._spec_conv_pair[slot][ci] = None
    cache.conv_states[slot][ci] = hist[:, T : T + 3, :]


def _hist_mode(cache, T: int) -> bool:
    return bool(getattr(cache, "_spec_recording", False)) and 2 <= T <= 32


# ----------------------------------------------------------------------------- Fast Embed & LM Head


class FastEmbed:
    """Bit-exact GPU embedding lookup loaded directly from `base.safetensors`."""

    def __init__(self, base: dict[str, Any], nb: int, eps: float):
        import mlx.core as mx

        self.embed_norm_w = base["embed.norm_w"].astype(mx.float32)
        self.inv_order_mx = base["embed.inv_order"]
        self.gpu_codes = base["embed.gpu_codes"]
        self.gpu_scales = base["embed.gpu_scales"]
        self.gpu_levels = base["embed.gpu_levels"]
        self.gpu_signs_all = base["embed.gpu_signs_all"]
        self.gpu_b_hi = base["embed.gpu_b_hi"]
        self.gpu_b_dims = base["embed.gpu_b_dims"]
        self.gpu_bit_offsets = base["embed.gpu_bit_offsets"]
        self.nb = int(nb)
        self.hidden_size = int(self.embed_norm_w.shape[0])
        self.eps = float(eps)
        self._fast = self.hidden_size == 2304

    def __call__(self, input_ids: list[int] | np.ndarray | Any):
        _ensure_upstream()
        import mlx.core as mx
        from runtime_mlx.inkling.fast_kernels import embed_lookup_gpu, rht_out_2304_fast
        from runtime_mlx.inkling.model import rms_norm

        ids_mx = (
            input_ids
            if isinstance(input_ids, mx.array)
            else mx.array(np.asarray(input_ids, dtype=np.int32))
        )
        q_out, b_idx = embed_lookup_gpu(
            ids_mx,
            self.inv_order_mx,
            self.gpu_b_hi,
            self.gpu_b_dims,
            self.gpu_codes,
            self.gpu_scales,
            self.gpu_levels,
            self.gpu_bit_offsets,
            self.nb,
        )
        h = rht_out_2304_fast(q_out, self.gpu_signs_all, b_idx)[None, :, :]
        return rms_norm(h, self.embed_norm_w, self.eps)


class _LazyDraftCache(dict):
    """Dict backing `lm_head._draft_cache` so `inkbench.shortlist.build(head, ids)`
    hits the zero-copy canonical Q4 shortlist slice automatically without needing
    `PackedLMHead.stage`."""

    def __init__(self, owner: "FastLMHead"):
        super().__init__()
        self._owner = owner

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        spec = self._owner._pending_shortlists.get(key)
        if spec is not None:
            self._owner._ensure_draft_head(*spec)
            return super().__contains__(key)
        return False

    def __getitem__(self, key: Any) -> Any:
        if not super().__contains__(key):
            spec = self._owner._pending_shortlists.get(key)
            if spec is not None:
                self._owner._ensure_draft_head(*spec)
        return super().__getitem__(key)


def _tier_partition(ord_idx: np.ndarray, ends: Sequence[int]) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Split ordered row indices into `(tier, positions, local_rows)` for tiers `[ends[i-1], ends[i])`."""
    out = []
    lo = 0
    for i, hi in enumerate(ends):
        pos = np.flatnonzero((ord_idx >= lo) & (ord_idx < hi))
        if pos.size:
            out.append((i, pos, (ord_idx[pos] - lo).astype(np.int32)))
        lo = hi
    return out


def _restore_order(positions: Sequence[np.ndarray]) -> np.ndarray | None:
    """Permutation `p` with `concat(parts)[p]` in original position order (`None` if identity)."""
    cat = np.concatenate(positions)
    if np.array_equal(cat, np.arange(cat.size)):
        return None
    return np.argsort(cat, kind="stable").astype(np.int32)


def _tier_bits_gs(wq, sc, hidden: int) -> tuple[int, int]:
    """`(bits, gs)` of a packed `uint32[rows, hidden * bits / 32]` slab with `sc[rows, hidden / gs]`."""
    return int(wq.shape[-1]) * 32 // hidden, hidden // int(sc.shape[-1])


def _dev_buf(a):
    """Flatten; tiny placeholder slabs are padded so MLX binds them as `device` buffers."""
    import mlx.core as mx

    flat = a.reshape(-1)
    if flat.size < 4096:
        return mx.concatenate([flat, mx.zeros((4096 - flat.size,), dtype=a.dtype)], axis=0)
    return flat


class FastLMHead:
    """Zero-RHT LM head with instant draft shortlist slicing.

    `head_codec='q4'` (v1/v2): one canonical-order affine slab `lm_head.{wq,sc,bi}`.
    `head_codec='tiered'` (v3, auto-detected from `lm_head.t0.wq`): rows in frequency
    `bucket_order` split into Q4_gs128 (`t0`), Q3_gs128 (`t1`) and LM2_gs64 (`t2`) slabs;
    `lm_head.order` maps tiered row -> vocab ID and `lm_head.inv_order` the reverse.
    """

    ARGMAX_SG = 4
    REQUANT_ROWS = 8192

    def __init__(
        self,
        base: dict[str, Any],
        cap: float,
        hidden_size: int,
        *,
        bits: int = 4,
        gs: int = 64,
        bucket_ends: Sequence[int] = (),
        exact_rows: bool = False,
    ):
        import mlx.core as mx

        self.cap = float(cap) if cap is not None else None
        self.hidden_size = int(hidden_size)
        self.codec = "full"
        self._fast = self.hidden_size == 2304
        self.exact_rows = bool(exact_rows)
        self.head_codec = "tiered" if "lm_head.t0.wq" in base else "q4"

        H = self.hidden_size
        if self.head_codec == "tiered":
            self.order_np = np.asarray(base["lm_head.order"], dtype=np.int32).reshape(-1)
            self.order_mx = mx.array(self.order_np)
            self.inv_order = base["lm_head.inv_order"].astype(mx.int32).reshape(-1)
            self._vocab_to_ord_np = np.asarray(self.inv_order, dtype=np.int32)
            self.vocab_size = int(self.order_np.size)
            self.t0 = tuple(base[f"lm_head.t0.{k}"] for k in ("wq", "sc", "bi"))
            self.t1 = tuple(base[f"lm_head.t1.{k}"] for k in ("wq", "sc", "bi"))
            self.t2 = tuple(base[f"lm_head.t2.{k}"] for k in ("wq", "sc"))
            if "lm_head.tier_ends" in base:
                ends = [int(v) for v in np.asarray(base["lm_head.tier_ends"]).reshape(-1)]
            else:
                e0 = int(self.t0[0].shape[0])
                ends = [e0, e0 + int(self.t1[0].shape[0]), self.vocab_size]
            if len(ends) != 3 or not 0 <= ends[0] <= ends[1] <= ends[2] == self.vocab_size:
                raise ValueError(f"bad lm_head tier ends {ends} for vocab {self.vocab_size}")
            self.t0_end, self.t1_end = ends[0], ends[1]
            self.t0_bits, self.t0_gs = _tier_bits_gs(self.t0[0], self.t0[1], H)
            self.t1_bits, self.t1_gs = _tier_bits_gs(self.t1[0], self.t1[1], H)
            self.t2_gs = H // int(self.t2[1].shape[-1])
            self.bits, self.gs = self.t0_bits, self.t0_gs
            self.wq = self.sc = self.bi = None
            # (lo, hi, codec, gs, arrays) per tier, in tiered row order.
            self._tiers = [
                (0, self.t0_end, _Q_CODEC.get(self.t0_bits, f"q{self.t0_bits}"), self.t0_gs, self.t0),
                (self.t0_end, self.t1_end, _Q_CODEC.get(self.t1_bits, f"q{self.t1_bits}"), self.t1_gs, self.t1),
                (self.t1_end, self.vocab_size, "lm2", self.t2_gs, self.t2),
            ]
        else:
            self.wq = base["lm_head.wq"]
            self.sc = base["lm_head.sc"]
            self.bi = base["lm_head.bi"]
            self.bits = int(bits)
            self.gs = int(gs)
            self.vocab_size = int(self.wq.shape[0])
            # Rows are already in canonical vocab order `0..vocab_size-1`.
            self.order_np = np.arange(self.vocab_size, dtype=np.int32)
            self.order_mx = mx.arange(self.vocab_size, dtype=mx.int32)
            self.inv_order = self.order_mx
            self._vocab_to_ord_np = self.order_np
            self._tiers = [
                (0, self.vocab_size, _Q_CODEC.get(self.bits, f"q{self.bits}"), self.gs, (self.wq, self.sc, self.bi))
            ]
        self.active_vocab_size = self.vocab_size

        # Fused LM head + argmax: every slab must have a row-exact `hacc` codec.
        live = [t for t in self._tiers if t[1] > t[0]]
        if all(t[2] in ("q3", "q4", "lm2") for t in live) and live and self._hacc_shape_ok():
            self._am_tiers = tuple((c, g) for _, _, c, g, _ in self._tiers)
            self._am_bufs = [_dev_buf(a) for *_, arrs in self._tiers for a in arrs]
            self._am_ends = [hi for _, hi, *_ in self._tiers[:-1]]
        else:
            self._am_tiers = None

        # Frequency-sorted bucket order from original checkpoint (used when shortlist_ids is None).
        if self.head_codec == "tiered":
            self._bucket_order_np = self.order_np
        elif "lm_head.bucket_order" in base:
            self._bucket_order_np = np.asarray(base["lm_head.bucket_order"], dtype=np.int32)
        else:
            self._bucket_order_np = self.order_np
        self._bucket_ends = [int(x) for x in bucket_ends]
        self.nb = len(self._bucket_ends) if self._bucket_ends else 1

        self._pending_shortlists: dict[tuple, tuple[int, int, np.ndarray | None]] = {}
        self._draft_cache: dict[tuple, tuple[Any, Any, Any, Any, int]] = _LazyDraftCache(self)
        self._draft_head_batched_topk_cache: dict[tuple, Any] = {}

    def _hacc_shape_ok(self) -> bool:
        try:
            for _, _, c, g, _ in self._tiers:
                _hacc_geometry(c, self.hidden_size, g)
        except ValueError:
            return False
        return True

    def resident_arrays(self) -> list[Any]:
        """Every device array this head keeps resident (for one-shot `mx.eval` at load)."""
        out = [a for *_, arrs in self._tiers for a in arrs]
        if self.head_codec == "tiered":
            out += [self.order_mx, self.inv_order]
        if self._am_tiers is not None:
            out += self._am_bufs
        return out

    def _tier_logits(self, tier, x2):
        """Logits of one slab (`float32[T, hi - lo]`), row-exact `hacc` for `T <= 32`."""
        import mlx.core as mx

        lo, hi, codec, gs, arrs = tier
        T, n = int(x2.shape[0]), int(x2.shape[1])
        if codec == "lm2":
            return lm2_linear_f32(x2, *arrs, gs=gs)
        bits = int(codec[1:])
        if hacc_ok(bits, n, gs, T):
            return _run_hacc(codec, [_as_f16_rows(x2, n)], arrs, hi - lo, n, gs)
        return mx.quantized_matmul(
            _as_f16_rows(x2, n), *arrs, transpose=True, group_size=gs, bits=bits
        ).astype(mx.float32)

    def _raw_logits(self, x2):
        if self.head_codec == "tiered":
            return self.scatter_to_vocab(self._ordered_logits(x2))
        return qlinear_f32(
            x2,
            self.wq,
            self.sc,
            self.bi,
            bits=self.bits,
            gs=self.gs,
            exact_rows=self.exact_rows,
        )

    def _ordered_logits(self, x2):
        """Logits in tiered row order (`order_mx[j]` is the vocab ID of column `j`)."""
        import mlx.core as mx

        if self.head_codec != "tiered":
            return self._raw_logits(x2)
        parts = [self._tier_logits(t, x2) for t in self._tiers if t[1] > t[0]]
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)

    def scatter_to_vocab(self, z_ordered):
        if self.head_codec == "tiered":
            return z_ordered[..., self.inv_order]
        return z_ordered

    def _fused_argmax(self, x2):
        """Ordered-row argmax `int32[T]` via the 1-launch LM head + argmax kernel (`T <= 32`)."""
        _ensure_upstream()
        import mlx.core as mx
        from runtime_mlx.inkling import fast_kernels as fk

        n = self.hidden_size
        x16 = _as_f16_rows(x2, n)
        T = int(x16.shape[0])
        V, sg = self.vocab_size, self.ARGMAX_SG

        def blk(t0: int, tb: int):
            kern, rpt = make_fused_lmhead_argmax_kernel(self._am_tiers, n, tb, sg)
            ntg = (V + rpt - 1) // rpt
            xb = x16 if (t0 == 0 and tb == T) else x16[t0 : t0 + tb]
            out_v, out_i = kern(
                inputs=[xb.reshape(-1), *self._am_bufs, fk._u32(V, ntg, *self._am_ends)],
                grid=(ntg * sg * 32, 1, 1),
                threadgroup=(sg * 32, 1, 1),
                output_shapes=[(tb, ntg), (tb, ntg)],
                output_dtypes=[mx.float32, mx.uint32],
            )
            best = mx.argmax(out_v, axis=-1)
            return mx.take_along_axis(out_i, best[:, None], axis=-1)[:, 0].astype(mx.int32)

        if T <= 8:
            return blk(0, T)
        return mx.concatenate([blk(t0, min(8, T - t0)) for t0 in range(0, T, 8)], axis=0)

    def __call__(self, h):
        _ensure_upstream()
        from runtime_mlx.inkling.model import softcap

        B, T, H = h.shape
        raw = self._raw_logits(h.reshape(B * T, H))
        return softcap(raw, self.cap).reshape(B, T, -1)

    def ordered_logits(self, h):
        B, T, H = h.shape
        return self._ordered_logits(h.reshape(B * T, H)).reshape(B, T, -1)

    def argmax(self, h):
        """Canonical vocab argmax; `T <= 32` (tiered, or `exact_rows`) uses the fused kernel."""
        import mlx.core as mx

        B, T, H = h.shape
        x2 = h.reshape(B * T, H)
        fused = self._am_tiers is not None and (self.head_codec == "tiered" or self.exact_rows)
        if fused and 1 <= B * T <= 32:
            idx = self._fused_argmax(x2)
            if self.head_codec == "tiered":
                idx = self.order_mx[idx]
            return idx.reshape(B, T)
        if self.head_codec == "tiered":
            idx = mx.argmax(self._ordered_logits(x2), axis=-1)
            return self.order_mx[idx].astype(mx.int32).reshape(B, T)
        raw = self._raw_logits(x2)
        return mx.argmax(raw, axis=-1).astype(mx.int32).reshape(B, T)

    # ------------------------------------------------------------------ shortlist rows

    def _dequant_ord_rows(self, ord_idx: np.ndarray):
        """float16 `[k, H]` weights of tiered rows `ord_idx` (any tier mix, original order)."""
        import mlx.core as mx

        from .fast_repack import lm2_dequant_mx

        parts, positions = [], []
        for ti, pos, local in _tier_partition(ord_idx, [t[1] for t in self._tiers]):
            _, _, codec, gs, arrs = self._tiers[ti]
            sel = mx.array(local)
            if codec == "lm2":
                w = lm2_dequant_mx(arrs[0][sel], arrs[1][sel], gs=gs)
            else:
                w = mx.dequantize(*(a[sel] for a in arrs), group_size=gs, bits=int(codec[1:]))
            parts.append(w.astype(mx.float16))
            positions.append(pos)
        perm = _restore_order(positions)
        out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        return out if perm is None else out[mx.array(perm)]

    def _requant_rows(self, ord_idx: np.ndarray, bits: int, gs: int):
        """Dequantize tiered rows and `mx.quantize` them at `(bits, gs)` in bounded chunks."""
        import mlx.core as mx

        chunks = []
        for c0 in range(0, int(ord_idx.size), self.REQUANT_ROWS):
            q = mx.quantize(self._dequant_ord_rows(ord_idx[c0 : c0 + self.REQUANT_ROWS]), group_size=gs, bits=bits)
            mx.eval(*q)
            chunks.append(q)
        if len(chunks) == 1:
            return chunks[0]
        return tuple(mx.concatenate(group, axis=0) for group in zip(*chunks))

    def extract_shortlist_rows(self, sel_ids: np.ndarray | Sequence[int], *, bits: int = 4, gs: int = 128):
        """`(wq, sc, bi, sel_mx)` at `(bits, gs)` for canonical vocab IDs `sel_ids`, in the given order.

        Rows already stored at `(bits, gs)` (legacy slab, or tiered Tier 0) are gathered
        without requantization; only the remaining rows are dequantized and re-quantized.
        """
        import mlx.core as mx

        sel = np.asarray(sel_ids, dtype=np.int32).reshape(-1)
        if sel.size == 0:
            raise ValueError("no shortlist IDs")
        if int(sel.min()) < 0 or int(sel.max()) >= self.vocab_size:
            raise ValueError(f"shortlist IDs must lie in [0, {self.vocab_size})")
        bits, gs = int(bits), int(gs)
        sel_mx = mx.array(sel)
        ord_idx = self._vocab_to_ord_np[sel]
        lo, hi, codec, t_gs, arrs = self._tiers[0]
        direct = codec == _Q_CODEC.get(bits, f"q{bits}") and t_gs == gs
        fast = (ord_idx < hi) if direct else np.zeros(sel.size, dtype=bool)
        if fast.all():
            o = mx.array(ord_idx)
            return arrs[0][o], arrs[1][o], arrs[2][o], sel_mx
        if not fast.any():
            return (*self._requant_rows(ord_idx, bits, gs), sel_mx)
        p_fast, p_slow = np.flatnonzero(fast), np.flatnonzero(~fast)
        o = mx.array(ord_idx[p_fast])
        slow = self._requant_rows(ord_idx[p_slow], bits, gs)
        perm = _restore_order([p_fast, p_slow])
        out = tuple(mx.concatenate([a[o], s], axis=0) for a, s in zip(arrs, slow))
        if perm is not None:
            out = tuple(a[mx.array(perm)] for a in out)
        return (*out, sel_mx)

    def _shortlist_key(
        self,
        max_buckets: int,
        bits: int,
        shortlist_ids: np.ndarray | Sequence[int] | None,
    ) -> tuple:
        if shortlist_ids is None:
            key = ("buckets", int(max_buckets), int(bits))
            self._pending_shortlists[key] = (int(max_buckets), int(bits), None)
            return key
        arr = np.asarray(shortlist_ids, dtype=np.int32).reshape(-1)
        digest = hashlib.blake2b(arr.tobytes(), digest_size=8).hexdigest()
        key = ("custom", digest, int(arr.size), int(bits))
        if key not in self._pending_shortlists:
            self._pending_shortlists[key] = (int(max_buckets), int(bits), arr.copy())
        return key

    def _ensure_draft_head(
        self,
        max_buckets: int = 5,
        bits: int = 4,
        shortlist_ids: np.ndarray | Sequence[int] | None = None,
    ):
        import mlx.core as mx

        key = self._shortlist_key(max_buckets, bits, shortlist_ids)
        if dict.__contains__(self._draft_cache, key):
            return dict.__getitem__(self._draft_cache, key)

        if shortlist_ids is None:
            if self._bucket_ends:
                nb = min(int(max_buckets), len(self._bucket_ends))
                n_rows = self._bucket_ends[nb - 1]
            else:
                n_rows = min(32768, self.vocab_size)
            sel_ids = self._bucket_order_np[:n_rows]
        else:
            raw_ids = np.asarray(shortlist_ids, dtype=np.int32).reshape(-1)
            valid = raw_ids[(raw_ids >= 0) & (raw_ids < self.vocab_size)]
            sel_ids = np.unique(valid).astype(np.int32)
            if sel_ids.size == 0:
                raise ValueError("no valid proposal IDs")

        # Draft heads run `mx.quantized_matmul(..., group_size=64)`.
        wq_sub, sc_sub, bi_sub, sel_mx = self.extract_shortlist_rows(sel_ids, bits=int(bits), gs=64)
        mx.eval(wq_sub, sc_sub, bi_sub, sel_mx)
        entry = (wq_sub, sc_sub, bi_sub, sel_mx, int(bits))
        dict.__setitem__(self._draft_cache, key, entry)
        return entry

    def get_draft_head_argmax(
        self,
        max_buckets: int = 5,
        bits: int = 4,
        shortlist_ids: np.ndarray | Sequence[int] | None = None,
    ):
        import mlx.core as mx

        wq_all, sc_all, bi_all, order_sub, qbits = self._ensure_draft_head(
            max_buckets, bits, shortlist_ids=shortlist_ids
        )

        def _draft_argmax(h_1d):
            scores = mx.quantized_matmul(
                h_1d.reshape(1, self.hidden_size).astype(mx.float16),
                wq_all,
                sc_all,
                bi_all,
                transpose=True,
                group_size=64,
                bits=qbits,
            )[0]
            return order_sub[mx.argmax(scores)]

        return _draft_argmax

    def get_draft_head_topk(
        self,
        max_buckets: int = 5,
        bits: int = 4,
        shortlist_ids: np.ndarray | Sequence[int] | None = None,
    ):
        import mlx.core as mx

        wq_all, sc_all, bi_all, order_sub, qbits = self._ensure_draft_head(
            max_buckets, bits, shortlist_ids=shortlist_ids
        )

        def _draft_topk(h, k: int = 1):
            scores = mx.quantized_matmul(
                h.reshape(-1, self.hidden_size).astype(mx.float16),
                wq_all,
                sc_all,
                bi_all,
                transpose=True,
                group_size=64,
                bits=qbits,
            )
            if k == 1:
                return order_sub[mx.argmax(scores, axis=-1, keepdims=True)].astype(mx.int32)
            part = mx.argpartition(-scores, k - 1, axis=-1)[:, :k]
            vals = mx.take_along_axis(scores, part, axis=-1)
            ord_k = mx.argsort(-vals, axis=-1)
            top_idx = mx.take_along_axis(part, ord_k, axis=-1)
            return order_sub[top_idx].astype(mx.int32)

        return _draft_topk

    def get_draft_head_batched_topk_probs(
        self,
        max_buckets: int = 5,
        bits: int = 4,
        shortlist_ids: np.ndarray | Sequence[int] | None = None,
    ):
        import mlx.core as mx

        cache_key = self._shortlist_key(max_buckets, bits, shortlist_ids)
        if cache_key in self._draft_head_batched_topk_cache:
            return self._draft_head_batched_topk_cache[cache_key]

        cap = float(self.cap or 0.0)
        wq_all, sc_all, bi_all, order_sub, qbits = self._ensure_draft_head(
            max_buckets, bits, shortlist_ids=shortlist_ids
        )

        def _make_compiled_post(k_val: int):
            if k_val == 1:
                @mx.compile
                def _post1(scores):
                    z = mx.tanh(scores / cap) * cap if cap > 0.0 else scores
                    lse = mx.logsumexp(z, axis=-1, keepdims=True)
                    idx = mx.argmax(z, axis=-1, keepdims=True).astype(mx.int32)
                    return order_sub[idx].astype(mx.int32), mx.exp(
                        mx.take_along_axis(z, idx, axis=-1) - lse
                    )

                return _post1

            @mx.compile
            def _postk(scores):
                z = mx.tanh(scores / cap) * cap if cap > 0.0 else scores
                lse = mx.logsumexp(z, axis=-1, keepdims=True)
                part = mx.argpartition(-z, k_val - 1, axis=-1)[:, :k_val]
                pv = mx.take_along_axis(z, part, axis=-1)
                ord_k = mx.argsort(-pv, axis=-1)
                idx = mx.take_along_axis(part, ord_k, axis=-1).astype(mx.int32)
                return order_sub[idx].astype(mx.int32), mx.exp(
                    mx.take_along_axis(pv, ord_k, axis=-1) - lse
                )

            return _postk

        post_by_k = {
            1: _make_compiled_post(1),
            2: _make_compiled_post(2),
            3: _make_compiled_post(3),
        }

        def _batched_topk_probs(h_bh, k: int):
            scores = mx.quantized_matmul(
                h_bh.reshape(-1, self.hidden_size).astype(mx.float16),
                wq_all,
                sc_all,
                bi_all,
                transpose=True,
                group_size=64,
                bits=qbits,
            ).astype(mx.float32)
            fn = post_by_k.get(k)
            if fn is None:
                fn = _make_compiled_post(int(k))
                post_by_k[k] = fn
            return fn(scores)

        self._draft_head_batched_topk_cache[cache_key] = _batched_topk_probs
        return _batched_topk_probs

    def get_draft_head_sampler(
        self,
        temp: float,
        top_p: float = 1.0,
        top_k: int = 0,
        max_buckets: int = 5,
        bits: int = 4,
    ):
        _ensure_upstream()
        import mlx.core as mx
        from runtime_mlx.inkling.model import logits_to_probs, softcap

        cap = self.cap
        wq_all, sc_all, bi_all, order_sub, qbits = self._ensure_draft_head(max_buckets, bits)

        def _draft_sample(h_1d):
            raw = mx.quantized_matmul(
                h_1d.reshape(1, self.hidden_size).astype(mx.float16),
                wq_all,
                sc_all,
                bi_all,
                transpose=True,
                group_size=64,
                bits=qbits,
            )[0]
            probs_q = logits_to_probs(
                softcap(raw.astype(mx.float32), cap),
                temp=temp,
                top_p=top_p,
                top_k=top_k,
            )
            logp = mx.where(probs_q > 0.0, mx.log(mx.maximum(probs_q, 1e-38)), -float("inf"))
            ord_tok = mx.random.categorical(logp).astype(mx.int32)
            return order_sub[ord_tok].astype(mx.int32), ord_tok, probs_q

        return _draft_sample


# ----------------------------------------------------------------------------- Fast MoE & Decoder Layer


class FastMoE:
    """Zero-RHT MoE.

    `moe_codec='q3'`: homogeneous affine Q3 experts with custom pure-ALU Q3 Metal
    kernels (`T <= 32`) and `mx.gather_qmm` (`T > 32` prefill or non-3-bit fallback).
    `moe_codec='lm_mix'`: per-expert LM2_gs64 / LM3_gs128 experts dispatched through
    one mixed kernel launch per side (`T > 32` runs in 32-token grouped slices).
    The codec is auto-detected from the arrays (`moe.gu.exp_meta` present -> lm_mix).
    """

    LM_RPS = 2
    LM_SG = 4
    # Neural-accelerator prefill for 64 <= T <= 256 lm_mix chunks (class-wide A/B switch).
    use_mma_prefill = True
    Q3_RPS = 4
    Q3_SG = 8

    def __init__(
        self,
        arrays: dict[str, Any],
        cfg,
        *,
        moe_bits: int = 3,
        moe_gs: int = 128,
        moe_codec: str | None = None,
        lm2_gs: int = 64,
        lm3_gs: int = 128,
    ):
        import mlx.core as mx

        self.cfg = cfg
        self.moe_bits = int(moe_bits)
        self.moe_gs = int(moe_gs)
        self.lm2_gs = int(lm2_gs)
        self.lm3_gs = int(lm3_gs)
        detected = "lm_mix" if "moe.gu.exp_meta" in arrays else "q3"
        if moe_codec is not None and moe_codec != detected:
            raise ValueError(
                f"meta.json moe_codec={moe_codec!r} but layer arrays are {detected!r}"
            )
        self.moe_codec = detected

        self.router_w = arrays["router.w"].astype(mx.float32)
        self.router_w_f16 = self.router_w.astype(mx.float16)
        self.router_bias = arrays["router.bias"].astype(mx.float32)

        geometry_ok = (
            cfg.hidden_size == 2304
            and cfg.intermediate_size == 1152
            and cfg.n_routed_experts == 128
            and cfg.num_experts_per_tok == 8
        )
        self._use_alu_q3 = False
        self._use_lm_mix = False

        if self.moe_codec == "lm_mix":
            if not geometry_ok:
                raise ValueError("lm_mix MoE requires the Inkling-2-Mini 2304/1152/128x8 geometry")
            def _dev_buf(k: str, a):
                # MLX binds tiny (1,1,1) placeholder slabs as `constant` instead of `device`;
                # pad ONLY empty weight/scale placeholders — never `exp_meta`!
                return mx.zeros((4096,), dtype=a.dtype) if (k != "exp_meta" and a.size < 4096) else a

            self.gu_lm = tuple(
                _dev_buf(k, arrays[f"moe.gu.{k}"])
                for k in ("lm2_wq", "lm2_sc", "lm3_wq", "lm3_sc", "exp_meta")
            )
            self.dn_lm = tuple(
                _dev_buf(k, arrays[f"moe.dn.{k}"])
                for k in ("lm2_wq", "lm2_sc", "lm3_wq", "lm3_sc", "exp_meta")
            )
            self._use_lm_mix = True
            self._sg = self.LM_SG
            rps = self.LM_RPS
            g = dict(lm2_gs=self.lm2_gs, lm3_gs=self.lm3_gs, rps=rps, sg=self._sg)
            self._t1_gu, rpt_gu = make_t1_lm_mix_kernel(2304, **g)
            self._t1_dn, rpt_dn = make_t1_lm_mix_kernel(1152, **g)
            self._grp_gu, _ = make_grouped_lm_mix_kernel(2304, **g, max_c=8)
            self._grp_dn, _ = make_grouped_lm_mix_kernel(1152, **g, max_c=8)
            self._mma_gu = self._mma_dn = None
            if nax_available():
                self._mma_gu = make_nax_lm_mix_kernel(2304, self.lm2_gs, self.lm3_gs)
                self._mma_dn = make_nax_lm_mix_kernel(1152, self.lm2_gs, self.lm3_gs)
        else:
            self.gu_wq = arrays["moe.gu.wq"]
            self.gu_sc = arrays["moe.gu.sc"]
            self.gu_bi = arrays["moe.gu.bi"]
            self.dn_wq = arrays["moe.dn.wq"]
            self.dn_sc = arrays["moe.dn.sc"]
            self.dn_bi = arrays["moe.dn.bi"]
            self.gu_q3 = (self.gu_wq, self.gu_sc, self.gu_bi)
            self.dn_q3 = (self.dn_wq, self.dn_sc, self.dn_bi)
            self._sg = self.Q3_SG
            self._use_alu_q3 = self.moe_bits == 3 and self.moe_gs % 32 == 0 and geometry_ok
            if self._use_alu_q3:
                rps = self.Q3_RPS
                self._t1_gu, rpt_gu = make_t1_alu_q3_kernel(2304, gs=self.moe_gs, rps=rps, sg=self._sg)
                self._t1_dn, rpt_dn = make_t1_alu_q3_kernel(1152, gs=self.moe_gs, rps=rps, sg=self._sg)
                self._grp_gu, _ = make_grouped_alu_q3_kernel(
                    2304, gs=self.moe_gs, rps=rps, sg=self._sg, max_c=8
                )
                self._grp_dn, _ = make_grouped_alu_q3_kernel(
                    1152, gs=self.moe_gs, rps=rps, sg=self._sg, max_c=8
                )
        if self._use_alu_q3 or self._use_lm_mix:
            self._ntg_gu = (2304 + rpt_gu - 1) // rpt_gu
            self._ntg_dn = (2304 + rpt_dn - 1) // rpt_dn
            self._gu_w = self.gu_lm if self._use_lm_mix else self.gu_q3
            self._dn_w = self.dn_lm if self._use_lm_mix else self.dn_q3

    def resident_arrays(self) -> list[Any]:
        """Every device array this MoE keeps resident (for one-shot `mx.eval` at load)."""
        experts = [*self.gu_lm, *self.dn_lm] if self.moe_codec == "lm_mix" else [
            self.gu_wq, self.gu_sc, self.gu_bi, self.dn_wq, self.dn_sc, self.dn_bi
        ]
        return [*experts, self.router_w_f16, self.router_bias]

    def _t1_side(self, kern, ntg: int, x_f16, weights, eids_flat, x_div: int):
        import mlx.core as mx
        from runtime_mlx.inkling import fast_kernels as fk

        return kern(
            inputs=[x_f16.reshape(-1), *weights, eids_flat, fk._u32(2304, x_div)],
            grid=(ntg * self._sg * 32, 8, 1),
            threadgroup=(self._sg * 32, 1, 1),
            output_shapes=[(8, 2304)],
            output_dtypes=[mx.float32],
        )[0]

    def _grouped(self, h_f16, logits_f16, T: int):
        """Fused router+plan -> grouped gu -> SwiGLU -> grouped dn for `1 <= T <= 32`."""
        import mlx.core as mx
        from runtime_mlx.inkling import fast_kernels as fk

        eids_flat, w_norm, plan, plan_cap = sigmoid_top8_norm_and_plan_c8(
            logits_f16, self.router_bias, self.cfg.route_scale
        )
        ns = T * 8
        p0_off = 1 + plan_cap
        p1_off = 1 + 2 * plan_cap

        def side(kern, ntg, x, weights, x_div):
            return kern(
                inputs=[x.reshape(-1), *weights, plan, fk._u32(2304, x_div, p0_off, p1_off)],
                grid=(ntg * self._sg * 32, ns, 1),
                threadgroup=(self._sg * 32, 1, 1),
                output_shapes=[(ns, 2304)],
                output_dtypes=[mx.float32],
            )[0]

        y_gu = side(self._grp_gu, self._ntg_gu, h_f16, self._gu_w, 8)
        act_f16 = softcapped_swiglu_f16(y_gu, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)
        y_dn = side(self._grp_dn, self._ntg_dn, act_f16, self._dn_w, 1)
        return y_dn, w_norm

    def _mma_prefill(self, h_f16, logits_f16, T: int):
        """Router -> expert-bucketed plan -> NAX gu -> SwiGLU -> NAX dn (`64 <= T <= 256`).

        Routing is `sigmoid_top8_norm_fast`, the arithmetic the grouped plan
        kernel shares, so `w_norm` and every expert choice match the 32-token
        path; only the expert matmul reduction order differs (FP16 x FP16
        products accumulated in FP32 per scale group, then scaled in FP32)."""
        import mlx.core as mx
        from runtime_mlx.inkling import fast_kernels as fk

        eids_flat, w_norm = fk.sigmoid_top8_norm_fast(
            logits_f16, self.router_bias, self.cfg.route_scale
        )
        plan, sorted_slots, mu = expert_bucket_plan(eids_flat)
        ns = T * 8

        def side(kern, x, weights, x_div):
            return kern(
                inputs=[x.reshape(-1), *weights, plan, sorted_slots, fk._u32(2304, x_div, mu)],
                grid=((2304 // NAX_ROWS) * 128, mu, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(ns, 2304)],
                output_dtypes=[mx.float32],
            )[0]

        y_gu = side(self._mma_gu, h_f16, self._gu_w, 8)
        act_f16 = softcapped_swiglu_f16(y_gu, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)
        y_dn = side(self._mma_dn, act_f16, self._dn_w, 1)
        return y_dn, w_norm

    def forward_fast(
        self,
        h_mlp_f16,
        residual,
        post_mlp_conv_w,
        cache,
        cache_slot: int,
        T: int,
        tree_lag=None,
    ):
        """Execute zero-RHT MoE + 1-launch `moe_wsum_sconv4_res_fused`."""
        _ensure_upstream()
        import mlx.core as mx
        from runtime_mlx.inkling import fast_kernels as fk

        logits_f16 = exact.matvec(h_mlp_f16, self.router_w_f16)
        fast_kernels = self._use_alu_q3 or self._use_lm_mix

        if fast_kernels and T == 1:
            eids_flat, w_norm = fk.sigmoid_top8_norm_fast(
                logits_f16, self.router_bias, self.cfg.route_scale
            )
            y_gu = self._t1_side(self._t1_gu, self._ntg_gu, h_mlp_f16, self._gu_w, eids_flat, 8)
            act_f16 = softcapped_swiglu_f16(
                y_gu, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap
            )
            y_dn = self._t1_side(self._t1_dn, self._ntg_dn, act_f16, self._dn_w, eids_flat, 1)
        elif fast_kernels and 2 <= T <= 32:
            y_dn, w_norm = self._grouped(h_mlp_f16, logits_f16, T)
        elif (
            self._use_lm_mix
            and self.use_mma_prefill
            and self._mma_gu is not None
            and MMA_MIN_T <= T <= 256
        ):
            # Prefill: bucket the chunk's assignments by expert, tiled FP32 MMA.
            y_dn, w_norm = self._mma_prefill(h_mlp_f16, logits_f16, T)
        elif self._use_lm_mix:
            # Prefill (T > 32): no gather_qmm for LM codecs -> 32-token grouped slices.
            y_parts, w_parts = [], []
            for t0 in range(0, T, 32):
                t1 = min(t0 + 32, T)
                y_c, w_c = self._grouped(h_mlp_f16[t0:t1], logits_f16[t0:t1], t1 - t0)
                y_parts.append(y_c)
                w_parts.append(w_c)
            y_dn = mx.concatenate(y_parts, axis=0)
            w_norm = mx.concatenate(w_parts, axis=0)
        else:
            # Prefill (T > 32) or non-Q3 fallback: native MLX gather_qmm!
            eids_flat, w_norm = fk.sigmoid_top8_norm_fast(
                logits_f16, self.router_bias, self.cfg.route_scale
            )
            eids_2d = eids_flat.reshape(T, 8)
            y_gu = mx.gather_qmm(
                h_mlp_f16[:, None, None, :],
                self.gu_wq,
                self.gu_sc,
                self.gu_bi,
                rhs_indices=eids_2d,
                transpose=True,
                group_size=self.moe_gs,
                bits=self.moe_bits,
            ).astype(mx.float32).reshape(T * 8, 2304)
            act_f16 = softcapped_swiglu_f16(
                y_gu, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap
            ).reshape(T, 8, 1, 1152)
            y_dn = mx.gather_qmm(
                act_f16,
                self.dn_wq,
                self.dn_sc,
                self.dn_bi,
                rhs_indices=eids_2d,
                transpose=True,
                group_size=self.moe_gs,
                bits=self.moe_bits,
            ).astype(mx.float32).reshape(T * 8, 2304)

        prev = cache.get_conv_prev(cache_slot, 3, 2304)
        if _hist_mode(cache, T):
            out, hist = moe_wsum_sconv4_res_hist(
                y_dn, w_norm, prev, post_mlp_conv_w, residual, T, tree_lag=tree_lag
            )
            _set_conv_hist(cache, cache_slot, 3, hist, T)
            return out
        out, new_prev, raw_sum = fk.moe_wsum_sconv4_res_fused(
            y_dn, w_norm, prev, post_mlp_conv_w, residual, T, tree_lag=tree_lag
        )
        cache.set_conv_after(cache_slot, 3, prev, raw_sum, new_prev)
        return out


class FastDecoderLayer:
    """Zero-RHT Inkling-2-Mini decoder layer with fused sliding/global QKV & ALU MoE."""

    def __init__(
        self,
        layer_idx: int,
        cfg,
        layer_path: Path,
        *,
        moe_bits: int = 3,
        moe_gs: int = 128,
        attn_bits: int = 4,
        attn_gs: int = 64,
        exact_rows: bool = False,
        msg_gate_fn=None,
        moe_codec: str | None = None,
        lm2_gs: int = 64,
        lm3_gs: int = 128,
    ):
        import mlx.core as mx

        self.layer_idx = int(layer_idx)
        self.cfg = cfg
        self.is_sliding = layer_idx in cfg.local_layer_ids
        self.is_loop = cfg.loop_start <= layer_idx < cfg.loop_end
        self.is_block_boundary = (layer_idx % cfg.n_layers_per_attn_res_block) == 0
        self.attn_bits = int(attn_bits)
        self.attn_gs = int(attn_gs)
        self.exact_rows = bool(exact_rows)
        self._msg_gate = msg_gate_fn if msg_gate_fn is not None else exact.message_gate(mx)

        st = dict(mx.load(str(layer_path)))

        # QKV layout in safetensors: q[0:3072], k[3072:4096], v[4096:5120], rel[5120:5504], o_gate[5504:8576].
        # ONE resident copy for every layer: shared-input visits run 1 matmul, split-input visits
        # (loop passes 1-2, global layers) run the 1-launch fused split-QKV kernel; `T > 32`
        # prefill / non-exact visits use zero-copy row views (q, k, v, rel+o_gate).
        self.qkv_all = (st["qkv.wq"], st["qkv.sc"], st["qkv.bi"])
        self.qkv_views = {
            name: tuple(a[lo:hi] for a in self.qkv_all)
            for name, (lo, hi) in (("q", (0, 3072)), ("k", K_ROWS), ("v", V_ROWS), ("ro", (5120, QKV_ROWS)))
        }

        self.o_proj = (st["o.wq"], st["o.sc"], st["o.bi"])

        # Steering weights
        self.attn_in_q = st["attn_in_q"].astype(mx.float32) if "attn_in_q" in st else None
        self.mlp_in_q = st["mlp_in_q"].astype(mx.float32)
        if self.is_sliding:
            self.in_ln = st["in_ln"].astype(mx.float32)
            self.k_conv_w = st["k_conv_w"].astype(mx.float32)
            self.v_conv_w = st["v_conv_w"].astype(mx.float32)
        else:
            self.q_in_ln = st["q_in_ln"].astype(mx.float32)
            self.k_in_ln = st["k_in_ln"].astype(mx.float32)
            self.v_in_ln = st["v_in_ln"].astype(mx.float32)
            self.qkv_in_ln = mx.stack([self.q_in_ln, self.k_in_ln, self.v_in_ln], axis=0)
            self.k_dyn_st = st["k_dyn_st"].astype(mx.float32)
            self.k_dyn_pr = st["k_dyn_pr"].astype(mx.float32)
            self.k_dyn_pr_f16 = self.k_dyn_pr.astype(mx.float16)
            self.v_dyn_st = st["v_dyn_st"].astype(mx.float32)
            self.v_dyn_pr = st["v_dyn_pr"].astype(mx.float32)
            self.v_dyn_pr_f16 = self.v_dyn_pr.astype(mx.float16)

        self.post_attn_ln = st["post_attn_ln"].astype(mx.float32)
        self.q_scale = st["q_scale"].astype(mx.float32)
        self.rel_scale = st["rel_scale"].astype(mx.float32)
        self.rel_proj = st["rel_proj"].astype(mx.float32)
        self.rel_proj_t_f16 = self.rel_proj.T.astype(mx.float16)
        self.sink_w = st["sink_w"].astype(mx.float32)
        self.sink_w_f16 = self.sink_w.astype(mx.float16)
        self.post_attn_conv_w = st["post_attn_conv_w"].astype(mx.float32)
        self.post_mlp_conv_w = st["post_mlp_conv_w"].astype(mx.float32)

        if self.is_loop:
            self.qkv_dh3 = st["qkv_dh3"].astype(mx.bfloat16)
            self.qkv_dm3 = st["qkv_dm3"].astype(mx.bfloat16)
            self.qkv_fm3 = st["qkv_fm3"].astype(mx.bfloat16)
            self.mlp_dh = st["mlp_dh"].astype(mx.bfloat16)
            self.mlp_dm = st["mlp_dm"].astype(mx.bfloat16)
            self.mlp_fm = st["mlp_fm"].astype(mx.bfloat16)

        self.moe = FastMoE(
            st,
            cfg,
            moe_bits=moe_bits,
            moe_gs=moe_gs,
            moe_codec=moe_codec,
            lm2_gs=lm2_gs,
            lm3_gs=lm3_gs,
        )

        # Evaluate resident tensors so temporary load dict is freed cleanly.
        to_eval = [
            *self.o_proj,
            self.mlp_in_q,
            self.post_attn_ln,
            self.q_scale,
            self.rel_scale,
            self.rel_proj_t_f16,
            self.sink_w_f16,
            self.post_attn_conv_w,
            self.post_mlp_conv_w,
            *self.moe.resident_arrays(),
            *self.qkv_all,
            *(a for view in self.qkv_views.values() for a in view),  # zero-copy row views
        ]
        if self.attn_in_q is not None:
            to_eval.append(self.attn_in_q)
        if self.is_sliding:
            to_eval.extend([self.in_ln, self.k_conv_w, self.v_conv_w])
        else:
            to_eval.extend([self.qkv_in_ln, self.k_dyn_st, self.k_dyn_pr_f16, self.v_dyn_st, self.v_dyn_pr_f16])
        if self.is_loop:
            to_eval.extend([self.qkv_dh3, self.qkv_dm3, self.qkv_fm3, self.mlp_dh, self.mlp_dm, self.mlp_fm])
        mx.eval(*to_eval)
        del st

    def _attend(
        self,
        q,
        kv_buf,
        rel_st,
        q_in,
        T: int,
        kv_len: int,
        kv_start: int,
        q_pos0: int,
        kv_cap: int,
        *,
        tree_depth=None,
        tree_mask=None,
        causal_paths=None,
        ancestry_table=None,
        kv_is_fp8: bool = False,
        kv_q4_sc=None,
        kv_lm_spec=None,
    ):
        """Exact SDPA dispatch: `inkbench.attention` for `2 <= T <= 32` FP16 linear/tree,
        `gqa_relpos_sinks_sdpa_fast` for `T == 1`, prefill `T > 32`, and quantized KV modes."""
        _ensure_upstream()
        import mlx.core as mx
        from runtime_mlx.inkling.fast_kernels import gqa_relpos_sinks_sdpa_fast

        if (
            2 <= T <= 32
            and causal_paths is not None
            and kv_buf is not None
            and kv_buf.dtype == mx.float16
            and not kv_is_fp8
            and kv_q4_sc is None
            and kv_lm_spec is None
        ):
            stored = kv_len - T
            if (
                stored >= 0
                and kv_len <= kv_cap
                and kv_start + stored == q_pos0
                and kv_buf.shape == (2, 8, kv_cap, 128)
                and (
                    (not self.is_sliding and kv_start == 0)
                    or (self.is_sliding and stored >= min(1024, q_pos0))
                )
            ):
                splits = attention.partitions(stored + 1, self.is_sliding)
                if splits == attention.partitions(kv_len, self.is_sliding):
                    return attention.attention(
                        q,
                        kv_buf,
                        rel_st,
                        self.rel_proj_t_f16,
                        q_in,
                        self.sink_w_f16,
                        T,
                        kv_len,
                        kv_start,
                        q_pos0,
                        kv_cap,
                        self.is_sliding,
                        ancestry_table,
                        splits,
                    )
                # Across a split-K boundary, keep serial per-query reduction order.
                queries = q.reshape(T, -1)
                relative = rel_st.reshape(T, -1)
                inputs = q_in.reshape(T, -1)
                result = []
                for i, path in enumerate(causal_paths):
                    buf, cap, active = kv_buf, kv_cap, stored + i + 1
                    if path is not None:
                        gather = mx.array([stored + j for j in path], dtype=mx.int32)
                        buf = mx.concatenate(
                            [kv_buf[:, :, :stored, :], mx.take(kv_buf, gather, axis=2)],
                            axis=2,
                        )
                        cap = active = stored + len(path)
                    result.append(
                        gqa_relpos_sinks_sdpa_fast(
                            queries[i : i + 1],
                            buf,
                            relative[i : i + 1],
                            self.rel_proj_t_f16,
                            inputs[i : i + 1],
                            self.sink_w_f16,
                            1,
                            active,
                            kv_start,
                            kv_start + active - 1,
                            cap,
                            self.is_sliding,
                        )
                    )
                return mx.concatenate(result, axis=0)

        return gqa_relpos_sinks_sdpa_fast(
            q,
            kv_buf,
            rel_st,
            self.rel_proj_t_f16,
            q_in,
            self.sink_w_f16,
            T,
            kv_len,
            kv_start,
            q_pos0,
            kv_cap,
            self.is_sliding,
            tree_depth=tree_depth,
            tree_mask=tree_mask,
            kv_fp8=kv_is_fp8,
            kv_q4_scales=kv_q4_sc,
            kv_lm_spec=kv_lm_spec,
        )

    def forward_fast(
        self,
        h,
        blocks_cat,
        n_blocks: int,
        q_pos0: int,
        T: int,
        cache,
        cache_slot: int,
        messages=None,
        tree_spec: dict | None = None,
        causal_paths=None,
        ancestry_table=None,
        kv_slot: int | None = None,
        kv_commit: bool = True,
    ):
        """Zero-RHT fused forward pass (`B=1`, `h` shape `[T, 2304]` float32)."""
        _ensure_upstream()
        import mlx.core as mx
        from runtime_mlx.inkling.fast_kernels import (
            block_attn_res_fused,
            kv_dyn_sconv4_norm_fused,
            kv_sconv4_norm_fused,
            msg_blend_norm_3x_fused,
            msg_blend_norm_fused,
            q_rel_clip_fused,
            qkv_rel_prep_sliding_fused,
            short_conv4_res_fused,
        )
        from runtime_mlx.inkling.model import rms_norm

        cfg = self.cfg
        block_residual = h
        tree_lag = tree_spec["lag_mx"] if tree_spec is not None else None
        tree_depth = tree_spec["depth_mx"] if tree_spec is not None else None
        tree_mask = tree_spec["mask_mx"] if tree_spec is not None else None

        # 1+2+3. AttnRes + optional message gates + LayerNorm + zero-RHT QKV/Rel/O_Gate + Q/Rel clip + KV conv/norm
        kp = cache.get_conv_prev(cache_slot, 0, 1024)
        vp = cache.get_conv_prev(cache_slot, 1, 1024)
        hist = _hist_mode(cache, T)

        if self.is_sliding and messages is None:
            # Shared-input sliding layer: 1 matmul -> 1-launch qkv_rel_prep_sliding_fused!
            if self.attn_in_q is not None:
                q_in = block_attn_res_fused(
                    self.attn_in_q, blocks_cat, n_blocks, h, norm_w=self.in_ln
                )[0]
            else:
                q_in = rms_norm(h, self.in_ln, cfg.rms_norm_eps)
            y_qkv = qlinear_f32(
                q_in,
                *self.qkv_all,
                bits=self.attn_bits,
                gs=self.attn_gs,
                exact_rows=self.exact_rows,
            )  # float32[T, 8576]
            o_gate_raw = y_qkv[:, 5504:8576]
            prep = qkv_rel_prep_sliding_hist if hist else qkv_rel_prep_sliding_fused
            q, rel_st, kv_f16, k_state, v_state = prep(
                y_qkv,
                self.q_scale,
                self.rel_scale,
                kp,
                self.k_conv_w,
                vp,
                self.v_conv_w,
                T,
                cfg.qk_l2_clip_threshold,
                cfg.rel_l2_clip_threshold,
                tree_lag=tree_lag,
            )
            if hist:
                _set_conv_hist(cache, cache_slot, 0, k_state, T)
                _set_conv_hist(cache, cache_slot, 1, v_state, T)
            else:
                cache.set_conv_after(cache_slot, 0, kp, y_qkv[:, 3072:4096].reshape(1, T, 1024), k_state)
                cache.set_conv_after(cache_slot, 1, vp, y_qkv[:, 4096:5120].reshape(1, T, 1024), v_state)
        else:
            # Split Q/K/V inputs (loop sliding passes 1-2 OR any global layer): fused split-QKV kernel.
            if self.is_sliding:
                h_a = block_attn_res_fused(self.attn_in_q, blocks_cat, n_blocks, h)[0]
                fg_mg3 = self._msg_gate(h_a, messages[:3], self.qkv_dh3, self.qkv_dm3, self.qkv_fm3)
                qkv_in = msg_blend_norm_3x_fused(
                    h_a, messages[:3], fg_mg3, self.in_ln, T, h_shared=True, norm_shared=True
                )
                q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]
            else:
                if self.attn_in_q is None:
                    qkv_h = mx.broadcast_to(h[None, :, :], (3, T, 2304))
                else:
                    qkv_h = block_attn_res_fused(self.attn_in_q, blocks_cat, n_blocks, h)
                if messages is not None:
                    fg_mg3 = self._msg_gate(
                        qkv_h, messages[:3], self.qkv_dh3, self.qkv_dm3, self.qkv_fm3
                    )
                    qkv_in = msg_blend_norm_3x_fused(
                        qkv_h, messages[:3], fg_mg3, self.qkv_in_ln, T, h_shared=False, norm_shared=False
                    )
                    q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]
                else:
                    q_in = rms_norm(qkv_h[0], self.q_in_ln, cfg.rms_norm_eps)
                    k_in = rms_norm(qkv_h[1], self.k_in_ln, cfg.rms_norm_eps)
                    v_in = rms_norm(qkv_h[2], self.v_in_ln, cfg.rms_norm_eps)

            if self.exact_rows and hacc_ok(self.attn_bits, int(q_in.shape[-1]), self.attn_gs, T):
                # 1 launch for all 8576 rows (row blocks read q_in / k_in / v_in).
                y_qkv = fused_split_qkv_f32(
                    q_in, k_in, v_in, *self.qkv_all, bits=self.attn_bits, gs=self.attn_gs
                )  # float32[T, 8576]
                q_raw = y_qkv[:, 0:3072]
                k_raw = y_qkv[:, 3072:4096]
                v_raw = y_qkv[:, 4096:5120]
                rel_raw = y_qkv[:, 5120:5504]
                o_gate_raw = y_qkv[:, 5504:8576]
            else:
                def lin(x, name):
                    return qlinear_f32(
                        x, *self.qkv_views[name], bits=self.attn_bits, gs=self.attn_gs, exact_rows=self.exact_rows
                    )

                q_raw = lin(q_in, "q")  # [T, 3072]
                k_raw = lin(k_in, "k")  # [T, 1024]
                v_raw = lin(v_in, "v")  # [T, 1024]
                y_ro = lin(q_in, "ro")  # [T, 3456] = [rel(384), o_gate(3072)]
                rel_raw = y_ro[:, 0:384]
                o_gate_raw = y_ro[:, 384:3456]

            q, rel_st = q_rel_clip_fused(
                q_raw,
                self.q_scale,
                rel_raw,
                self.rel_scale,
                q_pos0,
                T,
                self.is_sliding,
                cfg.qk_l2_clip_threshold,
                cfg.rel_l2_clip_threshold,
                cfg.log_scaling_alpha,
                cfg.log_scaling_n_floor,
                tree_depth=tree_depth,
            )
            if self.is_sliding:
                kv_conv = kv_sconv4_norm_hist if hist else kv_sconv4_norm_fused
                kv_f16, k_state, v_state = kv_conv(
                    kp, k_raw, self.k_conv_w, vp, v_raw, self.v_conv_w,
                    T, cfg.qk_l2_clip_threshold, tree_lag=tree_lag,
                )
            else:
                kv_conv = kv_dyn_sconv4_norm_hist if hist else kv_dyn_sconv4_norm_fused
                kv_f16, k_state, v_state = kv_conv(
                    kp, k_raw, k_in, self.k_dyn_st, self.k_dyn_pr_f16,
                    vp, v_raw, v_in, self.v_dyn_st, self.v_dyn_pr_f16,
                    T, cfg.qk_l2_clip_threshold, tree_lag=tree_lag,
                )
            if hist:
                _set_conv_hist(cache, cache_slot, 0, k_state, T)
                _set_conv_hist(cache, cache_slot, 1, v_state, T)
            else:
                cache.set_conv_after(cache_slot, 0, kp, k_raw.reshape(1, T, 1024), k_state)
                cache.set_conv_after(cache_slot, 1, vp, v_raw.reshape(1, T, 1024), v_state)

        # 4. KV cache update + exact SDPA
        use_kv_slot = cache_slot if kv_slot is None else kv_slot
        kv_buf, kv_len, kv_start, kv_cap, kv_is_fp8, kv_q4_sc = cache.update_kv_f16(
            use_kv_slot, kv_f16, self.is_sliding, commit=kv_commit, layer_idx=self.layer_idx
        )
        kv_lm_spec = None if kv_buf is not None else cache.lm_spec(use_kv_slot)
        attn_out = self._attend(
            q,
            kv_buf,
            rel_st,
            q_in,
            T,
            kv_len,
            kv_start,
            q_pos0,
            kv_cap,
            tree_depth=tree_depth,
            tree_mask=tree_mask,
            causal_paths=causal_paths,
            ancestry_table=ancestry_table,
            kv_is_fp8=kv_is_fp8,
            kv_q4_sc=kv_q4_sc,
            kv_lm_spec=kv_lm_spec,
        )

        # 5. Zero-RHT gated attention output -> O projection -> Post-Attn ShortConv4 (+ AttnRes boundary)
        o_in_f16 = gated_sigmoid_3072_f16(attn_out, o_gate_raw)
        o_out = qlinear_f32(
            o_in_f16, *self.o_proj, bits=self.attn_bits, gs=self.attn_gs, exact_rows=self.exact_rows
        )
        pa_prev = cache.get_conv_prev(cache_slot, 2, 2304)
        sconv = short_conv4_res_hist if hist else short_conv4_res_fused
        if self.is_block_boundary:
            h_post, new_pa = sconv(
                pa_prev, o_out, self.post_attn_conv_w, T, 2304, residual=None, tree_lag=tree_lag
            )
            residual = h_post
            local_blocks = (
                block_residual[None, :, :]
                if n_blocks == 0
                else mx.concatenate([blocks_cat, block_residual[None, :, :]], axis=0)
            )
            n_local = n_blocks + 1
        else:
            h_post, new_pa = sconv(
                pa_prev, o_out, self.post_attn_conv_w, T, 2304, residual=block_residual, tree_lag=tree_lag
            )
            residual = h_post
            local_blocks = blocks_cat
            n_local = n_blocks
        if hist:
            _set_conv_hist(cache, cache_slot, 2, new_pa, T)
        else:
            cache.set_conv_after(cache_slot, 2, pa_prev, o_out.reshape(1, T, 2304), new_pa)

        # 6. Zero-RHT MLP input AttnRes / MsgBlend + Norm
        if messages is None:
            h_mlp = block_attn_res_fused(
                self.mlp_in_q, local_blocks, n_local, h_post, norm_w=self.post_attn_ln
            )[0]
        else:
            h_m = block_attn_res_fused(self.mlp_in_q, local_blocks, n_local, h_post)[0]
            fg_mg = self._msg_gate(h_m, messages[3], self.mlp_dh, self.mlp_dm, self.mlp_fm)
            h_mlp = msg_blend_norm_fused(h_m, messages[3], fg_mg, self.post_attn_ln)

        # 7. Zero-RHT ALU MoE + post-MLP conv + residual
        return self.moe.forward_fast(
            h_mlp.astype(mx.float16),
            residual,
            self.post_mlp_conv_w,
            cache,
            cache_slot,
            T,
            tree_lag=tree_lag,
        )


# ----------------------------------------------------------------------------- Complete FastModel


class FastModel:
    """Zero-RHT ALU-unpacked Inkling-2-Mini runtime matching `Inkling2LoopPackedMLX`'s interface."""

    def __init__(
        self,
        fast_dir: str | Path,
        original_weights_dir: str | Path | None = None,
        *,
        exact_rows: bool = False,
        global_kv_mode: str | None = None,
    ):
        _ensure_upstream()
        import mlx.core as mx
        from runtime_mlx.inkling.model import Inkling2Config

        self.fast_dir = Path(fast_dir)
        self.original_weights_dir = (
            Path(original_weights_dir) if original_weights_dir is not None else None
        )
        self.exact_rows = bool(exact_rows)

        meta_path = self.fast_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Missing {meta_path}; run `python -m inkbench.fast_repack --out {self.fast_dir}` first"
            )
        self.meta: dict[str, Any] = json.loads(meta_path.read_text())

        cfg_path = self.fast_dir / "config.json"
        if not cfg_path.exists():
            if self.original_weights_dir is not None and (self.original_weights_dir / "config.json").exists():
                cfg_path = self.original_weights_dir / "config.json"
            else:
                raise FileNotFoundError(f"config.json not found in {self.fast_dir}")
        self.cfg = Inkling2Config.from_json(cfg_path)
        if global_kv_mode is not None:
            self.cfg.global_kv_mode = str(global_kv_mode).strip().lower()
            self.cfg.__post_init__()
        if not self.cfg.use_fast_metal:
            raise ValueError("FastModel requires full Inkling-2-Mini fast-metal geometry")

        self._fast = True
        self.split = None
        self.l18_memory = None

        moe_bits = int(self.meta.get("moe_bits", 3))
        moe_gs = int(self.meta.get("moe_gs", 128))
        attn_bits = int(self.meta.get("attn_bits", 4))
        attn_gs = int(self.meta.get("attn_gs", 64))
        head_bits = int(self.meta.get("head_bits", 4))
        head_gs = int(self.meta.get("head_gs", 64))
        # Absent in pre-LM checkpoints: FastMoE then auto-detects the codec from the arrays.
        moe_codec = self.meta.get("moe_codec")
        lm2_gs = int(self.meta.get("lm2_gs", 64))
        lm3_gs = int(self.meta.get("lm3_gs", 128))
        self.moe_codec = moe_codec

        # Load base tensors (embed, lm_head, global steering)
        base_file = self.fast_dir / self.meta.get("base_file", "base.safetensors")
        base = dict(mx.load(str(base_file)))
        self.final_in_q = base["final_in_q"].astype(mx.float32)
        self.final_norm_w = base["final_norm_w"].astype(mx.float32)
        self.message_in_q = base["message_in_q"].astype(mx.float32)
        self.embed = FastEmbed(base, int(self.meta.get("embed_nb", 8)), self.cfg.rms_norm_eps)
        self.lm_head = FastLMHead(
            base,
            self.cfg.final_logit_softcapping,
            self.cfg.hidden_size,
            bits=head_bits,
            gs=head_gs,
            bucket_ends=self.meta.get("lm_head_bucket_ends", ()),
            exact_rows=self.exact_rows,
        )
        mx.eval(
            self.final_in_q,
            self.final_norm_w,
            self.message_in_q,
            *self.lm_head.resident_arrays(),
            self.embed.gpu_codes,
        )
        self.head_codec = self.lm_head.head_codec
        del base
        mx.clear_cache()

        # Load all 24 physical layers sequentially
        msg_gate_fn = exact.message_gate(mx)
        layer_files = self.meta.get(
            "layer_files",
            [f"layer_{i:02d}.safetensors" for i in range(self.cfg.num_hidden_layers)],
        )
        self.layers: list[FastDecoderLayer] = []
        for i in range(self.cfg.num_hidden_layers):
            layer = FastDecoderLayer(
                i,
                self.cfg,
                self.fast_dir / layer_files[i],
                moe_bits=moe_bits,
                moe_gs=moe_gs,
                attn_bits=attn_bits,
                attn_gs=attn_gs,
                exact_rows=self.exact_rows,
                msg_gate_fn=msg_gate_fn,
                moe_codec=moe_codec,
                lm2_gs=lm2_gs,
                lm3_gs=lm3_gs,
            )
            self.layers.append(layer)
            # Pin the first layer's codec so a mixed checkpoint fails loudly.
            moe_codec = self.moe_codec = layer.moe.moe_codec
            if (i & 3) == 3:
                mx.clear_cache()
        gc.collect()
        mx.clear_cache()

    @classmethod
    def load(
        cls,
        fast_dir: str | Path = LOCAL / "weights_fast",
        original_weights_dir: str | Path | None = None,
        *,
        exact_rows: bool = False,
        global_kv_mode: str | None = None,
    ) -> "FastModel":
        """Load a repacked zero-RHT `FastModel` from `fast_dir`."""
        return cls(
            fast_dir,
            original_weights_dir,
            exact_rows=exact_rows,
            global_kv_mode=global_kv_mode,
        )

    def make_cache(self):
        _ensure_upstream()
        from runtime_mlx.inkling.model import Inkling2Cache

        return Inkling2Cache(self.cfg)

    def _forward_core_fast(
        self,
        input_ids: list[int] | np.ndarray | Any,
        cache,
        all_logits: bool = False,
        argmax_only: bool = False,
        ordered_only: bool = False,
        tap_visits: tuple[int, ...] = (),
        tree_spec: dict | None = None,
        skip_logits: bool = False,
    ):
        _ensure_upstream()
        import mlx.core as mx
        from runtime_mlx.inkling.fast_kernels import block_attn_res_fused

        cfg = self.cfg
        h = self.embed(input_ids)[0]  # float32[T, 2304]
        T = int(h.shape[0])
        q_pos0 = cache.seq_len
        blocks_cat = None
        n_blocks = 0
        tap_set = set(tap_visits)
        captured: dict[int, Any] = {}
        visit = 0

        # Precompute exact causal ancestry table once per block for `2 <= T <= 32`
        causal_paths = None
        ancestry_table = None
        if 2 <= T <= 32:
            causal_paths = exact.causal_paths(T, tree_spec)
            indices = attention.ancestry(causal_paths)
            if indices is not None:
                ancestry_table = mx.array(indices, dtype=mx.uint32)

        num_loop = cfg.loop_end - cfg.loop_start
        share_loop_kv = cfg.shared_loop_kv and (cfg.loop_passes > 1)
        final_loop_offset = cfg.num_hidden_layers + (cfg.loop_passes - 2) * num_loop - cfg.loop_start

        # 1. Pre-loop layers (L0..5)
        for i in range(cfg.loop_start):
            if visit in tap_set:
                captured[visit] = h
            L = self.layers[i]
            new_h = L.forward_fast(
                h, blocks_cat, n_blocks, q_pos0, T, cache, i,
                messages=None, tree_spec=tree_spec,
                causal_paths=causal_paths, ancestry_table=ancestry_table,
            )
            if L.is_block_boundary:
                blocks_cat = (
                    h[None, :, :]
                    if n_blocks == 0
                    else mx.concatenate([blocks_cat, h[None, :, :]], axis=0)
                )
                n_blocks += 1
            h = new_h
            visit += 1
            if i == 0:
                # Layer-0 early flush (as in `exact.py`): the GPU starts Layer 0 while
                # Python is still building the graph for Layers 1..23.
                mx.async_eval(h)
            elif (visit & 3) == 0:
                mx.async_eval(h)

        pre_loop_h = h
        pre_loop_blocks = blocks_cat
        num_pre = n_blocks

        # 2. Pass 0 over loop layers (L6..17)
        for i in range(cfg.loop_start, cfg.loop_end):
            if visit in tap_set:
                captured[visit] = h
            L = self.layers[i]
            sh = share_loop_kv and (not L.is_sliding)
            new_h = L.forward_fast(
                h, blocks_cat, n_blocks, q_pos0, T, cache, i,
                messages=None, tree_spec=tree_spec,
                causal_paths=causal_paths, ancestry_table=ancestry_table,
                kv_slot=(i + final_loop_offset) if sh else None,
                kv_commit=not sh,
            )
            if L.is_block_boundary:
                blocks_cat = (
                    h[None, :, :]
                    if n_blocks == 0
                    else mx.concatenate([blocks_cat, h[None, :, :]], axis=0)
                )
                n_blocks += 1
            h = new_h
            visit += 1
            if (visit & 3) == 0:
                mx.async_eval(h)

        # 3. Passes 1..loop_passes-1 over loop layers with cross-pass messages
        for loop_idx in range(1, cfg.loop_passes):
            prev_n = n_blocks - (num_pre + 1)
            prev_blocks = blocks_cat[num_pre + 1 :] if prev_n > 0 else None
            prev_h = h
            h = pre_loop_h
            blocks_cat = pre_loop_blocks
            n_blocks = num_pre
            cache_offset = cfg.num_hidden_layers + (loop_idx - 1) * num_loop - cfg.loop_start
            is_last_pass = loop_idx == (cfg.loop_passes - 1)
            for loop_layer_idx, i in enumerate(range(cfg.loop_start, cfg.loop_end)):
                if visit in tap_set:
                    captured[visit] = h
                L = self.layers[i]
                msgs = block_attn_res_fused(
                    self.message_in_q[loop_layer_idx], prev_blocks, prev_n, prev_h
                )  # [4, T, 2304]
                sh = share_loop_kv and (not L.is_sliding) and (not is_last_pass)
                new_h = L.forward_fast(
                    h, blocks_cat, n_blocks, q_pos0, T, cache, i + cache_offset,
                    messages=msgs, tree_spec=tree_spec,
                    causal_paths=causal_paths, ancestry_table=ancestry_table,
                    kv_slot=(i + final_loop_offset) if sh else None,
                    kv_commit=not sh,
                )
                if L.is_block_boundary:
                    blocks_cat = (
                        h[None, :, :]
                        if n_blocks == 0
                        else mx.concatenate([blocks_cat, h[None, :, :]], axis=0)
                    )
                    n_blocks += 1
                h = new_h
                visit += 1
                if (visit & 3) == 0:
                    mx.async_eval(h)

        # 4. Post-loop layers (L18..23)
        for i in range(cfg.loop_end, cfg.num_hidden_layers):
            if visit in tap_set:
                captured[visit] = h
            L = self.layers[i]
            new_h = L.forward_fast(
                h, blocks_cat, n_blocks, q_pos0, T, cache, i,
                messages=None, tree_spec=tree_spec,
                causal_paths=causal_paths, ancestry_table=ancestry_table,
            )
            if L.is_block_boundary:
                blocks_cat = (
                    h[None, :, :]
                    if n_blocks == 0
                    else mx.concatenate([blocks_cat, h[None, :, :]], axis=0)
                )
                n_blocks += 1
            h = new_h
            visit += 1
            if (visit & 3) == 0 and visit < 48:
                mx.async_eval(h)

        # 5. Final AttnRes + norm + zero-RHT canonical lm_head
        if skip_logits:
            if visit in tap_set:
                h = block_attn_res_fused(
                    self.final_in_q, blocks_cat, n_blocks, h, norm_w=self.final_norm_w
                )[0]
                captured[visit] = h
            cache.seq_len += T
            if tap_visits:
                taps = mx.stack([captured[v] for v in tap_visits], axis=1)
                return h, cache, taps
            return h, cache

        if not all_logits and visit not in tap_set and T > 1:
            b_last = (
                blocks_cat[:, -1:, :]
                if (blocks_cat is not None and n_blocks > 0)
                else blocks_cat
            )
            h_in = block_attn_res_fused(
                self.final_in_q, b_last, n_blocks, h[-1:, :], norm_w=self.final_norm_w
            )[0][None, :, :]
        else:
            h = block_attn_res_fused(
                self.final_in_q, blocks_cat, n_blocks, h, norm_w=self.final_norm_w
            )[0]  # [T, 2304]
            if visit in tap_set:
                captured[visit] = h
            h_in = h[None, :, :] if all_logits else h[-1:, :][None, :, :]

        cache.seq_len += T
        if argmax_only:
            out = self.lm_head.argmax(h_in)
        elif ordered_only:
            out = self.lm_head.ordered_logits(h_in)
        else:
            out = self.lm_head(h_in)

        if tap_visits:
            taps = mx.stack([captured[v] for v in tap_visits], axis=1)
            return out, cache, taps
        return out, cache

    def _forward_core(
        self,
        input_ids: list[int] | np.ndarray | Any,
        cache=None,
        all_logits: bool = False,
        argmax_only: bool = False,
        ordered_only: bool = False,
        tap_visits: tuple[int, ...] = (),
        tree_spec: dict | None = None,
        skip_logits: bool = False,
    ):
        if cache is None:
            cache = self.make_cache()
        return self._forward_core_fast(
            input_ids,
            cache,
            all_logits=all_logits,
            argmax_only=argmax_only,
            ordered_only=ordered_only,
            tap_visits=tap_visits,
            tree_spec=tree_spec,
            skip_logits=skip_logits,
        )

    def forward(self, input_ids, cache=None, tap_visits: tuple[int, ...] = ()):
        return self._forward_core(
            input_ids, cache=cache, all_logits=False, argmax_only=False, tap_visits=tap_visits
        )

    def forward_all_logits(self, input_ids, cache=None, tap_visits: tuple[int, ...] = (), tree_spec=None):
        return self._forward_core(
            input_ids, cache=cache, all_logits=True, argmax_only=False,
            tap_visits=tap_visits, tree_spec=tree_spec,
        )

    def forward_ordered_logits(self, input_ids, cache=None, tap_visits: tuple[int, ...] = ()):
        return self._forward_core(
            input_ids, cache=cache, all_logits=False, argmax_only=False,
            ordered_only=True, tap_visits=tap_visits,
        )

    def forward_all_ordered_logits(self, input_ids, cache=None, tap_visits: tuple[int, ...] = (), tree_spec=None):
        return self._forward_core(
            input_ids, cache=cache, all_logits=True, argmax_only=False,
            ordered_only=True, tap_visits=tap_visits, tree_spec=tree_spec,
        )

    def forward_argmax(self, input_ids, cache=None, tap_visits: tuple[int, ...] = ()):
        return self._forward_core(
            input_ids, cache=cache, all_logits=False, argmax_only=True, tap_visits=tap_visits
        )

    def forward_all_argmax(self, input_ids, cache=None, tap_visits: tuple[int, ...] = (), tree_spec=None):
        return self._forward_core(
            input_ids, cache=cache, all_logits=True, argmax_only=True,
            tap_visits=tap_visits, tree_spec=tree_spec,
        )

    def forward_prefill_chunk(self, input_ids, cache=None, tap_visits: tuple[int, ...] = ()):
        return self._forward_core(
            input_ids, cache=cache, tap_visits=tap_visits, skip_logits=True
        )

    def __call__(self, inputs, cache=None):
        c = cache[0] if isinstance(cache, list) and cache else cache
        logits, _ = self.forward(inputs, cache=c)
        return logits
