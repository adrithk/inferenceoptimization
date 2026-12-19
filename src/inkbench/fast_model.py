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
  - MLX `mx.quantized_matmul(..., bits=4, group_size=64)` for `qkv`, `o`, and
    `lm_head` (plus `exact_rows=True` pure-ALU Q4 dense kernel — half4 unpack,
    adaptive `sg`/`rps` occupancy — for bit-exact `T=1` vs `T=2..32` parity).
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


@lru_cache(maxsize=32)
def make_alu_q4_dense_kernel(
    n: int, gs: int = 64, t_blk: int = 1, sg: int | None = None, rps: int | None = None
):
    """Row-exact pure-ALU Q4 dense matmul (`x_f16[t_blk, n] @ W_q4^T -> float32[t_blk, m]`).

    Each 4-weight group is unpacked as `float4(fma(half4(nibbles), sc_h, bi_h))`
    (bit-identical for every `t_blk`), then accumulated with the exact same per-row
    FP32 `dot` + `simd_shuffle_xor` order across `t_blk = 1..8`, reading each Q4 weight
    row ONCE per tile of up to 8 tokens. `sg`/`rps` default to `q4_dense_occupancy`;
    they only change which rows a simdgroup owns, never a row's reduction order.
    """
    import mlx.core as mx

    d_sg, d_rps = q4_dense_occupancy(t_blk)
    sg = d_sg if sg is None else int(sg)
    rps = d_rps if rps is None else int(rps)
    if n % 32 != 0 or gs % 32 != 0:
        raise ValueError(f"Q4 dense kernel requires n ({n}) and gs ({gs}) divisible by 32")
    g_ratio = gs // 32
    if g_ratio < 1 or (g_ratio & (g_ratio - 1)) != 0:
        raise ValueError(f"gs/32 must be a power of 2, got gs={gs}")
    chunks32 = n // 32
    lpr = math.gcd(chunks32, 8)  # 8 for n=2304 (9 iters) and n=3072 (12 iters)
    iters = chunks32 // lpr
    groups_per_simd = 32 // lpr
    shift_lane = int(round(math.log2(lpr)))
    mask_lane = lpr - 1
    wpr = n // 8  # uint32 words/row (4-bit => 8 weights/uint32; multiple of 4 => 16B aligned uint4)
    spr = n // gs
    g_shift = int(round(math.log2(g_ratio)))
    rows_per_tg = sg * groups_per_simd * rps

    L = [
        "const uint tg = threadgroup_position_in_grid.x;",
        f"const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, hw = lane >> {shift_lane}u, hl = lane & {mask_lane}u;",
        "const uint m_rows = meta[0];",
        f"const uint r0 = ((tg * {sg}u + simd) * {groups_per_simd}u + hw) * {rps}u;",
        "if (r0 >= m_rows) return;",
    ]
    a = L.append

    def emit_q4_32(ind: str, hoisted: bool, r_idx: str) -> None:
        a(f"{ind}const uint4 ww = *(const device uint4*)(w_row + c * 4u);")
        a(f"{ind}const half sc_h = s_row[c >> {g_shift}u], bi_h = b_row[c >> {g_shift}u];")
        comps = ("x", "y", "z", "w")
        for q in range(8):
            comp = comps[q // 2]
            bsh = (q & 1) * 16
            nib = ", ".join(
                f"half((ww.{comp} >> {bsh + 4 * j}u) & 15u)"
                if (bsh + 4 * j) > 0
                else f"half(ww.{comp} & 15u)"
                for j in range(4)
            )
            a(f"{ind}{{ const float4 vf = float4(fma(half4({nib}), sc_h, bi_h));")
            for u in range(t_blk):
                if hoisted:
                    a(f"{ind}  acc{u}[{r_idx}] += dot(vf, xf{u}[{q}]);")
                else:
                    a(
                        f"{ind}  acc{u} += dot(vf, float4(*(const device half4*)(x + {(u * n)}u + col0 + {q * 4}u)));"
                    )
            a(f"{ind}}}")

    if rps > 1 and t_blk <= 4:
        # Hoist x across `rps` rows (same per-row dot order as the streaming branch).
        for u in range(t_blk):
            a(f"float acc{u}[{rps}]; for (uint r = 0; r < {rps}u; r++) acc{u}[r] = 0.0f;")
        a(f"#pragma clang loop unroll(disable)\nfor (uint it = 0; it < {iters}u; it++) {{ const uint c = hl + {lpr}u * it, col0 = c * 32u;")
        for u in range(t_blk):
            a(f"    float4 xf{u}[8];")
            for q in range(8):
                a(
                    f"    xf{u}[{q}] = float4(*(const device half4*)(x + {u * n}u + col0 + {q * 4}u));"
                )
        a(f"    #pragma unroll\n    for (uint r = 0; r < {rps}u; r++) {{ const uint row = min(r0 + r, m_rows - 1u);")
        a(f"        const device uint* w_row = wq + (ulong)row * {wpr}u;")
        a(f"        const device half* s_row = sc + (ulong)row * {spr}u;")
        a(f"        const device half* b_row = bi + (ulong)row * {spr}u;")
        emit_q4_32("        ", True, "r")
        a("    } }")
        a(f"#pragma unroll\nfor (uint r = 0; r < {rps}u; r++) {{")
        for u in range(t_blk):
            a(f"    float sv{u} = acc{u}[r];")
            st = lpr // 2
            while st >= 1:
                a(f"    sv{u} += simd_shuffle_xor(sv{u}, {st}u);")
                st //= 2
            a(f"    if (hl == 0u && r0 + r < m_rows) y[(ulong){u}u * m_rows + r0 + r] = sv{u};")
        a("}")
    else:
        # Stream x per row (rps rows owned by this lane group; rps == 1 by default).
        a(f"for (uint r = 0; r < {rps}u; r++) {{ const uint row = r0 + r; if (row >= m_rows) break;")
        for u in range(t_blk):
            a(f"    float acc{u} = 0.0f;")
        a(f"    const device uint* w_row = wq + (ulong)row * {wpr}u;")
        a(f"    const device half* s_row = sc + (ulong)row * {spr}u;")
        a(f"    const device half* b_row = bi + (ulong)row * {spr}u;")
        a(f"    #pragma clang loop unroll(disable)\n    for (uint it = 0; it < {iters}u; it++) {{ const uint c = hl + {lpr}u * it, col0 = c * 32u;")
        emit_q4_32("        ", False, "0")
        a("    }")
        for u in range(t_blk):
            a(f"    float sv{u} = acc{u};")
            st = lpr // 2
            while st >= 1:
                a(f"    sv{u} += simd_shuffle_xor(sv{u}, {st}u);")
                st //= 2
            a(f"    if (hl == 0u) y[(ulong){u}u * m_rows + row] = sv{u};")
        a("}")

    kern = mx.fast.metal_kernel(
        name=f"ink_alu_q4_dense_n{n}_gs{gs}_t{t_blk}_r{rps}_s{sg}",
        input_names=["x", "wq", "sc", "bi", "meta"],
        output_names=["y"],
        source="\n".join(L),
    )
    return kern, rows_per_tg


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
    """Execute zero-RHT quantized linear `x[T, n] @ W^T -> float32[T, m]`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    n = int(x_f32.shape[-1])
    x2 = x_f32.reshape(-1, n)
    T = int(x2.shape[0])
    x_f16 = x2 if x2.dtype == mx.float16 else x2.astype(mx.float16)

    if exact_rows and bits == 4 and 1 <= T <= 32 and n % 32 == 0 and gs % 32 == 0:
        m = int(wq.shape[0])

        def _run(x_blk, tb: int):
            sg, rps = q4_dense_occupancy(tb)
            kern, rpt = make_alu_q4_dense_kernel(n, gs, tb, sg, rps)
            ntg = (m + rpt - 1) // rpt
            return kern(
                inputs=[x_blk.reshape(-1), wq, sc, bi, fk._u32(m)],
                grid=(ntg * sg * 32, 1, 1),
                threadgroup=(sg * 32, 1, 1),
                output_shapes=[(tb, m)],
                output_dtypes=[mx.float32],
            )[0]

        if T <= 8:
            return _run(x_f16, T)
        parts = [_run(x_f16[t0 : t0 + min(8, T - t0)], min(8, T - t0)) for t0 in range(0, T, 8)]
        return mx.concatenate(parts, axis=0)

    return mx.quantized_matmul(
        x_f16,
        wq,
        sc,
        bi,
        transpose=True,
        group_size=gs,
        bits=bits,
    ).astype(mx.float32)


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


class FastLMHead:
    """Zero-RHT canonical-order Q4 LM head with instant draft shortlist slicing."""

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

        self.wq = base["lm_head.wq"]
        self.sc = base["lm_head.sc"]
        self.bi = base["lm_head.bi"]
        self.bits = int(bits)
        self.gs = int(gs)
        self.cap = float(cap) if cap is not None else None
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(self.wq.shape[0])
        self.active_vocab_size = self.vocab_size
        self.codec = "full"
        self._fast = self.hidden_size == 2304
        self.exact_rows = bool(exact_rows)

        # Rows are already in canonical vocab order `0..vocab_size-1`.
        self.order_np = np.arange(self.vocab_size, dtype=np.int32)
        self.order_mx = mx.arange(self.vocab_size, dtype=mx.int32)
        self.inv_order = self.order_mx
        self._vocab_to_ord_np = self.order_np

        # Frequency-sorted bucket order from original checkpoint (used when shortlist_ids is None).
        if "lm_head.bucket_order" in base:
            self._bucket_order_np = np.asarray(base["lm_head.bucket_order"], dtype=np.int32)
        else:
            self._bucket_order_np = self.order_np
        self._bucket_ends = [int(x) for x in bucket_ends]
        self.nb = len(self._bucket_ends) if self._bucket_ends else 1

        self._pending_shortlists: dict[tuple, tuple[int, int, np.ndarray | None]] = {}
        self._draft_cache: dict[tuple, tuple[Any, Any, Any, Any, int]] = _LazyDraftCache(self)
        self._draft_head_batched_topk_cache: dict[tuple, Any] = {}

    def _raw_logits(self, x2):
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
        return self._raw_logits(x2)

    def scatter_to_vocab(self, z_ordered):
        return z_ordered

    def __call__(self, h):
        _ensure_upstream()
        from runtime_mlx.inkling.model import softcap

        B, T, H = h.shape
        raw = self._raw_logits(h.reshape(B * T, H))
        return softcap(raw, self.cap).reshape(B, T, -1)

    def ordered_logits(self, h):
        B, T, H = h.shape
        return self._raw_logits(h.reshape(B * T, H)).reshape(B, T, -1)

    def argmax(self, h):
        import mlx.core as mx

        B, T, H = h.shape
        raw = self._raw_logits(h.reshape(B * T, H))
        return mx.argmax(raw, axis=-1).astype(mx.int32).reshape(B, T)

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

        sel_mx = mx.array(sel_ids, dtype=mx.int32)
        if int(bits) == self.bits and self.gs == 64:
            wq_sub = self.wq[sel_mx]
            sc_sub = self.sc[sel_mx]
            bi_sub = self.bi[sel_mx]
            qbits = self.bits
        else:
            w_deq = mx.dequantize(
                self.wq[sel_mx],
                self.sc[sel_mx],
                self.bi[sel_mx],
                group_size=self.gs,
                bits=self.bits,
            ).astype(mx.float16)
            wq_sub, sc_sub, bi_sub = mx.quantize(w_deq, group_size=64, bits=int(bits))
            qbits = int(bits)
        mx.eval(wq_sub, sc_sub, bi_sub, sel_mx)
        entry = (wq_sub, sc_sub, bi_sub, sel_mx, qbits)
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

        # QKV layout in safetensors: q[0:3072], k[3072:4096], v[4096:5120], rel[5120:5504], o_gate[5504:8576]
        qkv_wq, qkv_sc, qkv_bi = st["qkv.wq"], st["qkv.sc"], st["qkv.bi"]
        if self.is_sliding:
            # Shared-input sliding visits use 1 matmul against qkv_all [8576, 2304]
            self.qkv_all = (qkv_wq, qkv_sc, qkv_bi)
            if self.is_loop:
                # Loop sliding passes 1 & 2 have split Q/K/V inputs (via message gates) -> 3 matmuls
                self.qro = (
                    mx.concatenate([qkv_wq[:3072], qkv_wq[5120:]], axis=0),
                    mx.concatenate([qkv_sc[:3072], qkv_sc[5120:]], axis=0),
                    mx.concatenate([qkv_bi[:3072], qkv_bi[5120:]], axis=0),
                )
                self.k_proj = (qkv_wq[3072:4096], qkv_sc[3072:4096], qkv_bi[3072:4096])
                self.v_proj = (qkv_wq[4096:5120], qkv_sc[4096:5120], qkv_bi[4096:5120])
            else:
                self.qro = self.k_proj = self.v_proj = None
        else:
            # Global layers always use split Q/K/V -> materialize split slices and free qkv_all
            self.qkv_all = None
            self.qro = (
                mx.concatenate([qkv_wq[:3072], qkv_wq[5120:]], axis=0),
                mx.concatenate([qkv_sc[:3072], qkv_sc[5120:]], axis=0),
                mx.concatenate([qkv_bi[:3072], qkv_bi[5120:]], axis=0),
            )
            self.k_proj = (
                mx.contiguous(qkv_wq[3072:4096]),
                mx.contiguous(qkv_sc[3072:4096]),
                mx.contiguous(qkv_bi[3072:4096]),
            )
            self.v_proj = (
                mx.contiguous(qkv_wq[4096:5120]),
                mx.contiguous(qkv_sc[4096:5120]),
                mx.contiguous(qkv_bi[4096:5120]),
            )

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
        ]
        if self.qkv_all is not None:
            to_eval.extend(self.qkv_all)
        if self.qro is not None:
            to_eval.extend(self.qro)
            to_eval.extend(self.k_proj)
            to_eval.extend(self.v_proj)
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
            q, rel_st, kv_f16, new_kp, new_vp = qkv_rel_prep_sliding_fused(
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
            cache.set_conv_after(cache_slot, 0, kp, y_qkv[:, 3072:4096].reshape(1, T, 1024), new_kp)
            cache.set_conv_after(cache_slot, 1, vp, y_qkv[:, 4096:5120].reshape(1, T, 1024), new_vp)
        else:
            # Split Q/K/V inputs (loop sliding passes 1-2 OR any global layer): 3 matmuls (`qro`, `k`, `v`)!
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

            y_qro = qlinear_f32(
                q_in, *self.qro, bits=self.attn_bits, gs=self.attn_gs, exact_rows=self.exact_rows
            )  # [T, 6528] = [q(3072), rel(384), o_gate(3072)]
            k_raw = qlinear_f32(
                k_in, *self.k_proj, bits=self.attn_bits, gs=self.attn_gs, exact_rows=self.exact_rows
            )  # [T, 1024]
            v_raw = qlinear_f32(
                v_in, *self.v_proj, bits=self.attn_bits, gs=self.attn_gs, exact_rows=self.exact_rows
            )  # [T, 1024]

            q_raw = y_qro[:, 0:3072]
            rel_raw = y_qro[:, 3072:3456]
            o_gate_raw = y_qro[:, 3456:6528]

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
                kv_f16, new_kp, new_vp = kv_sconv4_norm_fused(
                    kp, k_raw, self.k_conv_w, vp, v_raw, self.v_conv_w,
                    T, cfg.qk_l2_clip_threshold, tree_lag=tree_lag,
                )
            else:
                kv_f16, new_kp, new_vp = kv_dyn_sconv4_norm_fused(
                    kp, k_raw, k_in, self.k_dyn_st, self.k_dyn_pr_f16,
                    vp, v_raw, v_in, self.v_dyn_st, self.v_dyn_pr_f16,
                    T, cfg.qk_l2_clip_threshold, tree_lag=tree_lag,
                )
            cache.set_conv_after(cache_slot, 0, kp, k_raw.reshape(1, T, 1024), new_kp)
            cache.set_conv_after(cache_slot, 1, vp, v_raw.reshape(1, T, 1024), new_vp)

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
        if self.is_block_boundary:
            h_post, new_pa = short_conv4_res_fused(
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
            h_post, new_pa = short_conv4_res_fused(
                pa_prev, o_out, self.post_attn_conv_w, T, 2304, residual=block_residual, tree_lag=tree_lag
            )
            residual = h_post
            local_blocks = blocks_cat
            n_local = n_blocks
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
            self.lm_head.wq,
            self.lm_head.sc,
            self.lm_head.bi,
            self.embed.gpu_codes,
        )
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
