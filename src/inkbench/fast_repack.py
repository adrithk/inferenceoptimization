"""Streaming layer-by-layer repacker: LookAtMyQuant -> zero-RHT ALU-unpacked MLX weights.

Converts `.local/weights/` (READ-ONLY — never modified!) into `.local/weights_fast/`
by processing ONE physical layer (`0..23`) at a time (keeping peak RAM < 2 GB):
  - MoE experts (`gu`, `dn`): GPU-dequantized 16 experts at a time via Metal kernel.
    Trellis experts (`fid != 7`) have both `signs_in` and `signs_out` RHTs folded
    into the weight matrix (`W_folded = R_out^T Q R_in`); native NVFP4 experts
    (`fid == 7`) are already unrotated and skip both RHT folds. With the default
    `--moe-codec lm_mix`, each expert becomes zero-bias Lloyd-Max LM2_gs64 (2.25 bpw)
    or LM3_gs128 (3.125 bpw) chosen per expert from its original LAMQ bpw and whether
    its layer is a loop layer (`--lm-loop-thresh` / `--lm-once-thresh`; ~8.82 GB
    total). `--moe-codec q3` keeps the original `mx.quantize(..., group_size=moe_gs,
    bits=moe_bits)` affine experts (default `3-bit, gs=128` -> ~9.94 GB).
  - Attention linears (`qkv_stage`: `[q, k, v, rel, o_gate]` and `o_stage`): GPU
    dequantized, folded (`signs_in` + `signs_out`), and quantized to
    `Q{--attn-bits}_gs{--attn-gs}` (default pure-ALU `Q4_gs128`; `--attn-bits 3`
    enables compact `Q3_gs128` and `--attn-bits 4 --attn-gs 64` reproduces v1/v2).
  - `lm_head`: GPU dequantized in 2048-row tiles, `signs_in` folded per bucket. Default
    `--head-codec tiered` keeps frequency (`bucket_order`) rows split into Q4_gs128
    (buckets 0..3), Q3_gs128 (bucket 4) and LM2_gs64 (buckets 5..7) slabs plus
    `lm_head.order` / `inv_order` / `tier_ends`; `--head-codec q4` quantizes to
    `Q{--head-bits}_gs{--head-gs}` and un-permutes back to canonical vocab order.
  - `embed` & global steering (`final_in_q`, `final_norm_w`, `message_in_q`):
    saved bit-exact into `base.safetensors`.

CLI usage:
    python -m inkbench.fast_repack --out .local/weights_fast_lm          # lm_mix
    python -m inkbench.fast_repack --moe-codec q3 --moe-bits 3 --moe-gs 128 --out .local/weights_fast
    python -m inkbench.fast_repack --attn-bits 4 --attn-gs 64 --head-codec q4 --out ...  # v2 layout
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import shutil
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import LOCAL

FORMAT_VERSION = "inkling2-fast-alu-v1"
FORMAT_VERSION_LM = "inkling2-fast-lm-v2"
FORMAT_VERSION_V3 = "inkling2-fast-lm-v3"
MOE_CODECS = ("lm_mix", "q3")
DEFAULT_MOE_CODEC = "lm_mix"
HEAD_CODECS = ("tiered", "q4")
DEFAULT_HEAD_CODEC = "tiered"
DEFAULT_LM_LOOP_THRESH = 2.25
DEFAULT_LM_ONCE_THRESH = 2.50
DEFAULT_MOE_BITS = 3
DEFAULT_MOE_GS = 128
DEFAULT_ATTN_BITS = 4
DEFAULT_ATTN_GS = 128
DEFAULT_HEAD_BITS = 4
DEFAULT_HEAD_GS = 128
DEFAULT_EXPERT_CHUNK = 16
DEFAULT_HEAD_TILE = 2048

# Tiered lm_head (rows in frequency `bucket_order`): Q4_gs128 | Q3_gs128 | LM2_gs64.
HEAD_T0_BITS, HEAD_T0_GS = 4, 128
HEAD_T1_BITS, HEAD_T1_GS = 3, 128
HEAD_T2_GS = 64

QKV_SLICES: dict[str, tuple[int, int]] = {
    "q": (0, 3072),
    "k": (3072, 4096),
    "v": (4096, 5120),
    "rel": (5120, 5504),
    "o_gate": (5504, 8576),
}


# ----------------------------------------------------------------------------- Lloyd-Max Codecs
#
# Zero-bias symmetric Lloyd-Max N(0,1) codebooks with ONE fp16 scale per group:
#   LM2_gs64  : 2-bit codes, 16 codes per uint32 (code j of a word at bit 2j), 2.250 bpw.
#   LM3_gs128 : 3-bit codes, 32 codes per 3 consecutive uint32 words (code k at bit 3k of
#               the 96-bit little-endian triple), 3.125 bpw.
# Code `c` always decodes to `LEVELS[c]` (levels sorted ascending).

LM2_LEVELS = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
LM2_TH = (-0.9815988, 0.0, 0.9815988)
LM2_GS = 64
LM3_LEVELS = (
    -2.1519457, -1.3439093, -0.7560052, -0.2450942,
    0.2450942, 0.7560052, 1.3439093, 2.1519457,
)
LM3_TH = (-1.7479275, -1.0499573, -0.5005497, 0.0, 0.5005497, 1.0499573, 1.7479275)
LM3_GS = 128

# LookAtMyQuant expert format name -> average bits per weight.
LAMQ_FMT_BPW: dict[str, float] = {
    "rtr1": 1.0,
    "rtr1p5": 1.5,
    "rtr2": 2.0,
    "rtr2p25": 2.25,
    "rtr2p5": 2.5,
    "rtr2p75": 2.75,
    "rtr3": 3.0,
    "rtr3p5": 3.5,
    "rtr4": 4.0,
    "rtr5": 5.0,
    "nvfp4": 4.0,
    "ht1": 1.0,
    "ht2": 2.0,
    "ht3": 3.0,
}
# Standard on-disk LookAtMyQuant expert IDs (used when manifest.json lacks `fmt_ids`).
LAMQ_STANDARD_FMT_IDS: dict[str, int] = {
    "ht1": 0, "ht2": 1, "ht3": 2, "rtr1": 3, "rtr2": 4, "rtr3": 5, "rtr4": 6, "nvfp4": 7,
    "rtr1p5": 8, "rtr2p25": 9, "rtr2p5": 10, "rtr2p75": 11, "rtr3p5": 12, "rtr5": 13,
}


def fid_bpw_map(manifest: dict[str, Any] | None) -> dict[int, float]:
    """Resolve `expert fid -> original LAMQ bpw` from `manifest['fmt_ids']` (name -> id).

    Falls back to the standard LookAtMyQuant ID map when the manifest (or its
    `fmt_ids`) is absent. Names without a known bpw (e.g. dense-only `lm*`) are skipped.
    """
    ids = (manifest or {}).get("fmt_ids") or LAMQ_STANDARD_FMT_IDS
    return {int(fid): LAMQ_FMT_BPW[name] for name, fid in ids.items() if name in LAMQ_FMT_BPW}


def lm_codec_for(
    layer_idx: int,
    orig_bpw: float,
    loop_start: int,
    loop_end: int,
    loop_thresh: float = DEFAULT_LM_LOOP_THRESH,
    once_thresh: float = DEFAULT_LM_ONCE_THRESH,
) -> str:
    """Loop-aware codec choice: `'lm2'` (LM2_gs64) or `'lm3'` (LM3_gs128).

    Loop layers (`loop_start <= layer_idx < loop_end`, visited once per loop pass)
    take LM2 only when the original expert bpw <= `loop_thresh`; outer layers
    (visited once) take LM2 when bpw <= `once_thresh`.
    """
    is_loop = loop_start <= layer_idx < loop_end
    thresh = loop_thresh if is_loop else once_thresh
    return "lm2" if float(orig_bpw) <= float(thresh) + 1e-9 else "lm3"


def lm2_byte_table() -> list[tuple[float, float, float, float]]:
    """`kLM2_BYTE[256]`: byte `b` -> levels of codes `(b & 3, b>>2 & 3, b>>4 & 3, b>>6 & 3)`."""
    return [tuple(LM2_LEVELS[(b >> (2 * j)) & 3] for j in range(4)) for b in range(256)]


def lm3_pair_table() -> list[tuple[float, float]]:
    """`kLM3_PAIR[64]`: 6-bit pair `p` -> levels of codes `(p & 7, p >> 3 & 7)`."""
    return [(LM3_LEVELS[p & 7], LM3_LEVELS[(p >> 3) & 7]) for p in range(64)]


def _pack_lm2_xp(codes, xp):
    """Pack 2-bit codes `[..., n]` -> `uint32[..., n // 16]` (works for numpy and mlx.core)."""
    n = int(codes.shape[-1])
    if n % 16 != 0:
        raise ValueError(f"LM2 packing requires n % 16 == 0, got n={n}")
    c = codes.astype(xp.uint32).reshape(*codes.shape[:-1], n // 16, 16)
    word = c[..., 0] & 3
    for j in range(1, 16):
        word = word | ((c[..., j] & 3) << (2 * j))
    return word


def _pack_lm3_xp(codes, xp):
    """Pack 3-bit codes `[..., n]` -> `uint32[..., n * 3 // 32]` (numpy or mlx.core).

    Each 32-code block occupies 3 consecutive little-endian words; code `k` starts at
    bit `3k` of the 96-bit triple (codes 10 and 21 straddle a word boundary).
    """
    n = int(codes.shape[-1])
    if n % 32 != 0:
        raise ValueError(f"LM3 packing requires n % 32 == 0, got n={n}")
    c = codes.astype(xp.uint32).reshape(*codes.shape[:-1], n // 32, 32)
    words: list[Any] = [None, None, None]

    def _or(wi: int, term) -> None:
        words[wi] = term if words[wi] is None else (words[wi] | term)

    for k in range(32):
        wi, off = divmod(3 * k, 32)
        ck = c[..., k] & 7
        if off + 3 <= 32:
            _or(wi, ck << off)
        else:
            lo_bits = 32 - off
            _or(wi, (ck & ((1 << lo_bits) - 1)) << off)
            _or(wi + 1, ck >> lo_bits)
    out = xp.stack(words, axis=-1)
    return out.reshape(*codes.shape[:-1], (n * 3) // 32)


def pack_lm2_codes(codes_u8: np.ndarray) -> np.ndarray:
    """NumPy reference: 2-bit codes `[..., n]` -> `uint32[..., n // 16]`."""
    return _pack_lm2_xp(np.asarray(codes_u8), np).astype(np.uint32)


def unpack_lm2_codes(wq_u32: np.ndarray, n: int) -> np.ndarray:
    """NumPy reference: `uint32[..., n // 16]` -> `uint8[..., n]` codes."""
    w = np.asarray(wq_u32, dtype=np.uint32)
    if int(w.shape[-1]) * 16 != n:
        raise ValueError(f"LM2 words {w.shape[-1]} != n/16 for n={n}")
    shifts = (2 * np.arange(16, dtype=np.uint32))
    codes = (w[..., None] >> shifts) & np.uint32(3)
    return codes.reshape(*w.shape[:-1], n).astype(np.uint8)


def pack_lm3_codes(codes_u8: np.ndarray) -> np.ndarray:
    """NumPy reference: 3-bit codes `[..., n]` -> `uint32[..., n * 3 // 32]`."""
    return _pack_lm3_xp(np.asarray(codes_u8), np).astype(np.uint32)


def unpack_lm3_codes(wq_u32: np.ndarray, n: int) -> np.ndarray:
    """NumPy reference: `uint32[..., n * 3 // 32]` -> `uint8[..., n]` codes."""
    w = np.asarray(wq_u32, dtype=np.uint32)
    if int(w.shape[-1]) * 32 != n * 3:
        raise ValueError(f"LM3 words {w.shape[-1]} != 3n/32 for n={n}")
    tri = w.reshape(*w.shape[:-1], n // 32, 3).astype(np.uint64)
    bits96_lo = tri[..., 0] | (tri[..., 1] << np.uint64(32))  # bits 0..63
    hi = tri[..., 2]  # bits 64..95
    out = np.empty((*w.shape[:-1], n // 32, 32), dtype=np.uint8)
    for k in range(32):
        b = 3 * k
        if b + 3 <= 64:
            v = (bits96_lo >> np.uint64(b)) & np.uint64(7)
        elif b >= 64:
            v = (hi >> np.uint64(b - 64)) & np.uint64(7)
        else:  # straddles bit 64 (k = 21: bits 63..65)
            lo_n = 64 - b
            v = ((bits96_lo >> np.uint64(b)) | (hi << np.uint64(lo_n))) & np.uint64(7)
        out[..., k] = v.astype(np.uint8)
    return out.reshape(*w.shape[:-1], n)


def _lm_assign_mx(w, levels: tuple[float, ...], th: tuple[float, ...], gs: int):
    """Groupwise Lloyd-Max assignment with 2-pass least-squares fp16 scale refinement.

    Identical math to `sim_lloyd_max`: RMS init -> nearest centroid -> fp16
    `sc = (w.q)/(q.q)` -> re-assign with `sc` -> final fp16 `sc`.
    Returns `(codes uint8[..., m, n], sc float16[..., m, n // gs])`.
    """
    import mlx.core as mx

    shape = tuple(int(s) for s in w.shape)
    n = shape[-1]
    if n % gs != 0:
        raise ValueError(f"n={n} must be divisible by gs={gs}")
    wg = w.astype(mx.float32).reshape(-1, gs)
    lev = mx.array(np.asarray(levels, dtype=np.float32))

    def _assign(z):
        idx = mx.zeros(z.shape, dtype=mx.int32)
        for t in th:
            idx = idx + (z > float(t)).astype(mx.int32)
        return idx

    rms = mx.sqrt(mx.mean(wg * wg, axis=-1, keepdims=True) + 1e-12)
    q = lev[_assign(wg / rms)]
    sc = (mx.sum(wg * q, axis=-1, keepdims=True) / (mx.sum(q * q, axis=-1, keepdims=True) + 1e-12)).astype(mx.float16)
    idx2 = _assign(wg / mx.maximum(sc.astype(mx.float32), 1e-8))
    q2 = lev[idx2]
    sc2 = (mx.sum(wg * q2, axis=-1, keepdims=True) / (mx.sum(q2 * q2, axis=-1, keepdims=True) + 1e-12)).astype(mx.float16)
    codes = idx2.astype(mx.uint8).reshape(shape)
    return codes, sc2.reshape(*shape[:-1], n // gs)


def quantize_pack_lm2(w_f32, gs: int = LM2_GS, *, return_codes: bool = False):
    """GPU-vectorized LM2 quantize + pack: `w[..., m, n]` -> `(uint32[..., m, n//16], f16[..., m, n//gs])`."""
    import mlx.core as mx

    codes, sc = _lm_assign_mx(w_f32, LM2_LEVELS, LM2_TH, gs)
    wq = _pack_lm2_xp(codes, mx)
    return (wq, sc, codes) if return_codes else (wq, sc)


def quantize_pack_lm3(w_f32, gs: int = LM3_GS, *, return_codes: bool = False):
    """GPU-vectorized LM3 quantize + pack: `w[..., m, n]` -> `(uint32[..., m, 3n//32], f16[..., m, n//gs])`."""
    import mlx.core as mx

    codes, sc = _lm_assign_mx(w_f32, LM3_LEVELS, LM3_TH, gs)
    wq = _pack_lm3_xp(codes, mx)
    return (wq, sc, codes) if return_codes else (wq, sc)


def lm_dequant_np(wq_u32: np.ndarray, sc_f16: np.ndarray, n: int, codec: str) -> np.ndarray:
    """NumPy dequant of one packed LM matrix using fp16-rounded levels (what the kernel reads)."""
    if codec == "lm2":
        codes, levels, gs = unpack_lm2_codes(wq_u32, n), LM2_LEVELS, LM2_GS
    elif codec == "lm3":
        codes, levels, gs = unpack_lm3_codes(wq_u32, n), LM3_LEVELS, LM3_GS
    else:
        raise ValueError(f"unknown LM codec {codec!r}")
    lev = np.asarray(levels, dtype=np.float16).astype(np.float32)
    sc = np.repeat(np.asarray(sc_f16, dtype=np.float16).astype(np.float32), gs, axis=-1)
    return lev[codes] * sc


def lm2_dequant_mx(wq, sc, gs: int = LM2_GS):
    """MLX LM2 dequant `uint32[..., m, n/16]` -> `float16[..., m, n]` as the kernels read it
    (`fp16 level * fp16 scale`, rounded to fp16)."""
    import mlx.core as mx

    shifts = mx.array(np.arange(0, 32, 2, dtype=np.uint32))
    codes = (wq[..., None] >> shifts) & 3
    n = int(wq.shape[-1]) * 16
    codes = codes.reshape(*wq.shape[:-1], n).astype(mx.int32)
    lev = mx.array(np.asarray(LM2_LEVELS, dtype=np.float16))
    return lev[codes] * mx.repeat(sc.astype(mx.float16), gs, axis=-1)


def head_tier_ends(bucket_ends, vocab_size: int) -> tuple[int, int, int]:
    """`(t0_end, t1_end, V)` of the tiered lm_head in frequency (`bucket_order`) rows.

    With LookAtMyQuant's 8 buckets, Tier 0 = buckets 0..3 (Q4_gs128), Tier 1 = bucket 4
    (Q3_gs128), Tier 2 = buckets 5..7 (LM2_gs64). Fewer buckets fall back to `V // 2` and
    `V // 8` rows. Any tier may be empty for tiny synthetic heads.
    """
    V = int(vocab_size)
    ends = [int(e) for e in bucket_ends]
    t0 = ends[3] if len(ends) >= 5 else V // 2
    t1 = ends[4] if len(ends) >= 6 else min(V, t0 + V // 8)
    t0 = max(0, min(t0, V))
    t1 = max(t0, min(t1, V))
    return t0, t1, V


def format_version(moe_codec: str, head_codec: str = "q4", attn_bits: int = 4) -> str:
    """Checkpoint format tag: v3 for a tiered head or Q3 attention, else the v1/v2 tags."""
    if head_codec == "tiered" or int(attn_bits) == 3:
        return FORMAT_VERSION_V3
    return FORMAT_VERSION_LM if moe_codec == "lm_mix" else FORMAT_VERSION


def _safetensors_header(path: Path) -> dict[str, Any]:
    """Tensor header of a safetensors file (header-only read, no tensor data)."""
    with open(path, "rb") as f:
        hlen = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(hlen))
    header.pop("__metadata__", None)
    return header


def _safetensors_keys(path: Path) -> set[str]:
    """Tensor names in a safetensors file (header-only read, no tensor data)."""
    return set(_safetensors_header(path))


def _ensure_upstream() -> None:
    upstream = str(LOCAL / "upstream")
    if upstream not in sys.path:
        sys.path.insert(0, upstream)


def _cos_and_rel(a, b) -> tuple[float, float]:
    import mlx.core as mx

    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    cos = float(
        (mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af) * mx.sum(bf * bf)) + 1e-12)).item()
    )
    rel = float(
        (mx.sqrt(mx.sum((af - bf) ** 2)) / (mx.sqrt(mx.sum(af * af)) + 1e-12)).item()
    )
    return cos, rel


# ----------------------------------------------------------------------------- GPU MoE Dequant Kernel


@lru_cache(maxsize=64)
def make_moe_dequant_kernel(
    n: int,
    active_fids: tuple[int, ...],
    scalar_fids: tuple[int, ...],
    out_f32: bool = True,
):
    """Metal kernel dequantizing a contiguous slice of experts from `UnifiedMoESide`.

    Handles all periodic/scalar trellis formats (`rtr1..rtr5`, `rtr1p5..rtr3p5`)
    and native NVFP4 (`fid == 7`). Outputs `float32[e_count, m_rows, n]` (or
    `float16` if `out_f32=False`) directly in one GPU launch.
    """
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling.kernels import _TrellisWindow

    if n % 16 != 0:
        raise ValueError(f"MoE column width n={n} must be divisible by 16")
    out_t = "float" if out_f32 else "half"
    cast_out = "" if out_f32 else "(half)"
    has_nv = 7 in active_fids
    header: list[str] = []
    ha = header.append

    for fid in active_fids:
        if fid == 7:
            wpr_nv, spr_nv = n // 8, n // 16
            ha(
                f"inline void dq_f7(const device uint* ecodes, const device uchar* env_s, float eout, "
                f"const device half* lut_e2m1, const device half* lut_e4m3, device {out_t}* out_row, uint row, uint c) {{"
            )
            ha(f"    const ulong base = (ulong)row * {wpr_nv}u + 2u * c;")
            ha("    const uint w0 = ecodes[base], w1 = ecodes[base + 1u];")
            ha(
                f"    const float sc = (float)lut_e4m3[env_s[(ulong)row * {spr_nv}u + c]] * eout;"
            )
            ha(f"    device {out_t}* dst = out_row + c * 16u;")
            for k in range(8):
                ha(
                    f"    dst[{k}] = {cast_out}((float)lut_e2m1[(w0 >> {k * 4}u) & 15u] * sc);"
                )
            for k in range(8):
                ha(
                    f"    dst[{8 + k}] = {cast_out}((float)lut_e2m1[(w1 >> {k * 4}u) & 15u] * sc);"
                )
            ha("}")
        else:
            if fid not in fk._RTR_FORMAT:
                raise ValueError(
                    f"Unsupported expert format fid={fid} in fast_repack (expected periodic rtr* or nvfp4=7)"
                )
            if fid not in scalar_fids:
                raise ValueError(
                    f"Scalar trellis fid={fid} missing from UnifiedMoESide scalar_fids={scalar_fids}"
                )
            wpr_c = fk._trellis_wpr(n, fid)
            w = _TrellisWindow(fk._RTR_FORMAT[fid], n, 16)
            span = w.offsets[0] + 12
            max_off = 32 - math.gcd(32, w.bits)
            loads = (span + max_off + 31) // 32
            n_words = (span + 31) // 32
            states = [
                f"extract_bits(w{wi}, {off}u, 12u)"
                if off + 12 <= 32
                else f"(((w{wi} >> {off}u) | (w{wi + 1} << {32 - off}u)) & 4095u)"
                for bit in w.offsets
                for wi, off in [divmod(bit, 32)]
            ]
            ha(
                f"inline void dq_f{fid}(const device uint* ecodes, const device half* escales, "
                f"const device half* lut, device {out_t}* out_row, uint row, uint c) {{"
            )
            ha(
                f"    const uint bit_base = ({w.chunks - 1}u - c) * {w.bits}u, word_base = bit_base >> 5;"
            )
            if max_off:
                ha("    const uint sh = bit_base & 31u;")
            ha(
                f"    const device uint* stream = ecodes + (ulong)row * {wpr_c}u + word_base;"
            )
            for i in range(loads):
                ha(
                    f"    const uint raw{i} = word_base + {i}u < {w.wpr}u ? stream[{i}] : 0u;"
                )
            for i in range(n_words):
                val = f"raw{i}"
                if max_off:
                    val += " >> sh"
                    if i + 1 < loads:
                        val += f" | (sh ? raw{i + 1} << (32u - sh) : 0u)"
                ha(f"    const uint w{i} = {val};")
            ha("    const float sc = (float)escales[row];")
            ha(f"    device {out_t}* dst = out_row + c * 16u;")
            for k in range(16):
                ha(f"    dst[{k}] = {cast_out}((float)lut[{states[k]}] * sc);")
            ha("}")

    lines = [
        "const uint c = thread_position_in_grid.x;",
        "const uint row = thread_position_in_grid.y;",
        "const uint ei_rel = thread_position_in_grid.z;",
        "const uint m_rows = meta[0], e_start = meta[1];",
        f"if (c >= {n // 16}u || row >= m_rows) return;",
        "const uint eid = e_start + ei_rel;",
        "const uint fid = exp_fid[eid];",
        "const device uint* ecodes = codes + exp_code_off[eid];",
        "const device half* escales = scales + exp_scale_off[eid];",
        f"device {out_t}* out_row = out + ((ulong)ei_rel * m_rows + row) * {n}u;",
        "switch (fid) {",
    ]
    for fid in active_fids:
        if fid == 7:
            lines.append(
                "  case 7u: dq_f7(ecodes, nv_scales + exp_nv_scale_off[eid], nv_outer[eid], "
                "lut_e2m1, lut_e4m3, out_row, row, c); break;"
            )
        else:
            lut_off = scalar_fids.index(fid) * 4096
            lines.append(
                f"  case {fid}u: dq_f{fid}(ecodes, escales, scalar_luts + {lut_off}u, out_row, row, c); break;"
            )
    lines.append("}")

    in_names = [
        "codes",
        "scales",
        "exp_fid",
        "exp_code_off",
        "exp_scale_off",
        "scalar_luts",
        "meta",
    ]
    if has_nv:
        in_names += [
            "nv_scales",
            "exp_nv_scale_off",
            "nv_outer",
            "lut_e2m1",
            "lut_e4m3",
        ]
    tag = "_".join(str(f) for f in active_fids)
    dt_tag = "f32" if out_f32 else "f16"
    return mx.fast.metal_kernel(
        name=f"ink_dq_moe_{dt_tag}_n{n}_f{tag}",
        input_names=in_names,
        output_names=["out"],
        header="\n".join(header),
        source="\n".join(lines),
    )


def dequant_moe_side(side, e_start: int = 0, e_count: int | None = None, *, out_f32: bool = True):
    """Dequantize `e_count` experts starting at `e_start` from a `UnifiedMoESide`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    if getattr(side, "n_rg", 1) != 1:
        raise ValueError(f"fast_repack requires n_rg == 1, got {side.n_rg}")
    if e_count is None:
        e_count = side.n_experts - e_start
    active_fids = tuple(sorted(set(np.asarray(side.exp_fid).tolist())))
    scalar_fids = fk._moe_scalar_fids(tuple(side.fids))
    kern = make_moe_dequant_kernel(side.n_cols, active_fids, scalar_fids, out_f32=out_f32)
    tail = list(side._nv_args) if 7 in active_fids else []
    n_chunks = side.n_cols // 16
    tg_x = math.gcd(n_chunks, 32)
    tg_y = min(side.m_rows, max(1, 128 // tg_x))
    return kern(
        inputs=[
            side.codes,
            side.scales,
            side._kern_fid,
            side.exp_code_off,
            side.exp_scale_off,
            side._lut_args[-1],
            fk._u32(side.m_rows, e_start),
            *tail,
        ],
        grid=(n_chunks, side.m_rows, e_count),
        threadgroup=(tg_x, tg_y, 1),
        output_shapes=[(e_count, side.m_rows, side.n_cols)],
        output_dtypes=[mx.float32 if out_f32 else mx.float16],
    )[0]


# ----------------------------------------------------------------------------- Rotation Folding Helpers


def fold_matrix_rht(w_f32, signs_in, signs_out=None):
    """Fold both `signs_in` (cols) and optional `signs_out` (rows) into a 2D weight matrix `[m, n]`.

    LookAtMyQuant computes:
        y = ((x @ R_in^T) @ Q^T) @ R_out = x @ (R_out^T @ Q @ R_in)^T
    where `rht_apply_out(Z, s)` computes `Z @ R_s` for every row of `Z` (valid for
    both Sylvester and asymmetric Paley Hadamard factors). Therefore:
        W_in     = Q @ R_in          = rht_apply_out(Q, signs_in)
        W_folded = R_out^T @ W_in    = rht_apply_out(W_in^T, signs_out)^T
    """
    _ensure_upstream()
    from runtime_mlx.inkling.kernels import rht_apply_out

    w = rht_apply_out(w_f32, signs_in)
    if signs_out is not None:
        w = rht_apply_out(w.T, signs_out).T
    return w


def fold_experts_rht(w_f32, signs_in, signs_out=None):
    """Fold `signs_in` and optional `signs_out` into a batch of trellis experts `[c, m, n]`."""
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling.kernels import rht_apply_out

    c, m, n = int(w_f32.shape[0]), int(w_f32.shape[1]), int(w_f32.shape[2])
    w = rht_apply_out(w_f32.reshape(-1, n), signs_in).reshape(c, m, n)
    mx.eval(w)
    if signs_out is not None:
        w = (
            rht_apply_out(w.transpose(0, 2, 1).reshape(-1, m), signs_out)
            .reshape(c, n, m)
            .transpose(0, 2, 1)
        )
        mx.eval(w)
    return w


def repack_moe_side(
    side,
    signs_in,
    signs_out,
    *,
    bits: int = DEFAULT_MOE_BITS,
    gs: int = DEFAULT_MOE_GS,
    chunk_size: int = DEFAULT_EXPERT_CHUNK,
    verify: bool = False,
) -> tuple[Any, Any, Any, dict[str, float]]:
    """Stream-repack all 128 experts of one MoE side (`gu` or `dn`) in `chunk_size` slices.

    Native NVFP4 experts (`fid == 7`) are already in the unrotated basis and skip
    both `signs_in` and `signs_out` folding.
    """
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling.kernels import rht_apply_in, rht_apply_out

    n_exp = int(side.n_experts)
    m, n = int(side.m_rows), int(side.n_cols)
    exp_fid_np = np.asarray(side.exp_fid, dtype=np.int32)
    wqs, scs, bis = [], [], []
    stats: dict[str, float] = {}

    verify_tr_eid = next((e for e in range(n_exp) if exp_fid_np[e] != 7), None) if verify else None
    verify_nv_eid = next((e for e in range(n_exp) if exp_fid_np[e] == 7), None) if verify else None

    for e0 in range(0, n_exp, chunk_size):
        ec = min(chunk_size, n_exp - e0)
        fids_c = exp_fid_np[e0 : e0 + ec]
        is_nv = fids_c == 7

        w = dequant_moe_side(side, e0, ec, out_f32=True)
        mx.eval(w)

        def _check_eid(eid_global: int, w_folded_single, is_native: bool, label: str) -> None:
            mx.random.seed(17 + eid_global)
            x_raw = mx.random.normal((1, n)).astype(mx.float16)
            x_rot = rht_apply_in(x_raw.astype(mx.float32), signs_in).astype(mx.float16)
            e_arr = mx.array([eid_global], dtype=mx.uint32)
            y_ref = side(x_rot, e_arr, x_div=1, x_raw_f16=x_raw)
            if (not is_native) and signs_out is not None:
                y_ref = rht_apply_out(y_ref, signs_out)
            y_fold = x_raw.astype(mx.float32) @ w_folded_single.T
            mx.eval(y_ref, y_fold)
            c_v, r_v = _cos_and_rel(y_ref, y_fold)
            stats[f"{label}_cos"] = c_v
            stats[f"{label}_rel"] = r_v

        if not np.any(is_nv):
            w_fold = fold_experts_rht(w, signs_in, signs_out)
            del w
            if verify_tr_eid is not None and e0 <= verify_tr_eid < e0 + ec:
                _check_eid(verify_tr_eid, w_fold[verify_tr_eid - e0], False, "tr")
            wq, sc, bi = mx.quantize(w_fold.astype(mx.float16), group_size=gs, bits=bits)
            mx.eval(wq, sc, bi)
            del w_fold
        elif np.all(is_nv):
            if verify_nv_eid is not None and e0 <= verify_nv_eid < e0 + ec:
                _check_eid(verify_nv_eid, w[verify_nv_eid - e0], True, "nv")
            wq, sc, bi = mx.quantize(w.astype(mx.float16), group_size=gs, bits=bits)
            mx.eval(wq, sc, bi)
            del w
        else:
            nv_ids = np.flatnonzero(is_nv).astype(np.int32)
            tr_ids = np.flatnonzero(~is_nv).astype(np.int32)
            w_nv = w[mx.array(nv_ids)]
            if verify_nv_eid is not None and e0 <= verify_nv_eid < e0 + ec:
                loc = int(np.where(nv_ids == (verify_nv_eid - e0))[0][0])
                _check_eid(verify_nv_eid, w_nv[loc], True, "nv")
            wq_nv, sc_nv, bi_nv = mx.quantize(w_nv.astype(mx.float16), group_size=gs, bits=bits)
            mx.eval(wq_nv, sc_nv, bi_nv)
            del w_nv

            w_tr = w[mx.array(tr_ids)]
            del w
            w_tr_fold = fold_experts_rht(w_tr, signs_in, signs_out)
            del w_tr
            if verify_tr_eid is not None and e0 <= verify_tr_eid < e0 + ec:
                loc = int(np.where(tr_ids == (verify_tr_eid - e0))[0][0])
                _check_eid(verify_tr_eid, w_tr_fold[loc], False, "tr")
            wq_tr, sc_tr, bi_tr = mx.quantize(w_tr_fold.astype(mx.float16), group_size=gs, bits=bits)
            mx.eval(wq_tr, sc_tr, bi_tr)
            del w_tr_fold

            order = np.concatenate([nv_ids, tr_ids])
            inv = np.empty(ec, dtype=np.int32)
            inv[order] = np.arange(ec, dtype=np.int32)
            inv_mx = mx.array(inv)
            wq = mx.concatenate([wq_nv, wq_tr], axis=0)[inv_mx]
            sc = mx.concatenate([sc_nv, sc_tr], axis=0)[inv_mx]
            bi = mx.concatenate([bi_nv, bi_tr], axis=0)[inv_mx]
            mx.eval(wq, sc, bi)
            del wq_nv, sc_nv, bi_nv, wq_tr, sc_tr, bi_tr

        wqs.append(wq)
        scs.append(sc)
        bis.append(bi)
        mx.clear_cache()

    wq_all = mx.concatenate(wqs, axis=0)
    sc_all = mx.concatenate(scs, axis=0)
    bi_all = mx.concatenate(bis, axis=0)
    mx.eval(wq_all, sc_all, bi_all)
    del wqs, scs, bis
    return wq_all, sc_all, bi_all, stats


def side_lm_codecs(
    exp_fid,
    layer_idx: int,
    loop_start: int,
    loop_end: int,
    fid_bpw: dict[int, float],
    loop_thresh: float = DEFAULT_LM_LOOP_THRESH,
    once_thresh: float = DEFAULT_LM_ONCE_THRESH,
) -> tuple[list[str], np.ndarray]:
    """Per-expert codecs plus `exp_meta = (local_idx << 1) | is_lm3` (uint32[n_experts])."""
    fids = np.asarray(exp_fid, dtype=np.int64).reshape(-1)
    codecs: list[str] = []
    meta = np.zeros(fids.size, dtype=np.uint32)
    n2 = n3 = 0
    for e, fid in enumerate(fids.tolist()):
        if fid not in fid_bpw:
            raise ValueError(f"layer {layer_idx} expert {e}: unknown LAMQ fid={fid} (no bpw)")
        codec = lm_codec_for(layer_idx, fid_bpw[fid], loop_start, loop_end, loop_thresh, once_thresh)
        codecs.append(codec)
        if codec == "lm3":
            meta[e] = (n3 << 1) | 1
            n3 += 1
        else:
            meta[e] = n2 << 1
            n2 += 1
    return codecs, meta


def repack_moe_side_lm_mix(
    side,
    signs_in,
    signs_out,
    *,
    layer_idx: int,
    loop_start: int,
    loop_end: int,
    fid_bpw: dict[int, float],
    loop_thresh: float = DEFAULT_LM_LOOP_THRESH,
    once_thresh: float = DEFAULT_LM_ONCE_THRESH,
    chunk_size: int = DEFAULT_EXPERT_CHUNK,
    quant_batch: int = 4,
    verify: bool = False,
) -> tuple[dict[str, Any], dict[str, float], dict[str, int]]:
    """Stream-repack one MoE side into mixed LM2_gs64 / LM3_gs128 experts.

    Returns `(arrays, stats, counts)` where `arrays` has keys `lm2_wq, lm2_sc,
    lm3_wq, lm3_sc, exp_meta`. Empty codec slabs are replaced by a `(1, 1, 1)`
    placeholder so Metal never binds a 0-byte buffer.
    """
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling.kernels import rht_apply_in, rht_apply_out

    n_exp = int(side.n_experts)
    m, n = int(side.m_rows), int(side.n_cols)
    if n % LM3_GS != 0 or n % LM2_GS != 0:
        raise ValueError(f"LM codecs require n % {LM3_GS} == 0, got n={n}")
    exp_fid_np = np.asarray(side.exp_fid, dtype=np.int32)
    codecs, exp_meta = side_lm_codecs(
        exp_fid_np, layer_idx, loop_start, loop_end, fid_bpw, loop_thresh, once_thresh
    )
    stats: dict[str, float] = {}
    lm2_wqs, lm2_scs, lm3_wqs, lm3_scs = [], [], [], []

    verify_tr_eid = next((e for e in range(n_exp) if exp_fid_np[e] != 7), None) if verify else None
    verify_nv_eid = next((e for e in range(n_exp) if exp_fid_np[e] == 7), None) if verify else None
    verify_rt = (
        {c: next((e for e in range(n_exp) if codecs[e] == c), None) for c in ("lm2", "lm3")}
        if verify
        else {}
    )

    def _fold_check(eid: int, w_single, is_native: bool, label: str) -> None:
        mx.random.seed(17 + eid)
        x_raw = mx.random.normal((1, n)).astype(mx.float16)
        x_rot = rht_apply_in(x_raw.astype(mx.float32), signs_in).astype(mx.float16)
        y_ref = side(x_rot, mx.array([eid], dtype=mx.uint32), x_div=1, x_raw_f16=x_raw)
        if (not is_native) and signs_out is not None:
            y_ref = rht_apply_out(y_ref, signs_out)
        y_fold = x_raw.astype(mx.float32) @ w_single.T
        mx.eval(y_ref, y_fold)
        stats[f"{label}_cos"], stats[f"{label}_rel"] = _cos_and_rel(y_ref, y_fold)

    def _roundtrip_check(codec: str, wq_one, sc_one, codes_one, w_single) -> None:
        wq_np = np.array(wq_one)
        codes_np = np.array(codes_one)
        unpack = unpack_lm2_codes if codec == "lm2" else unpack_lm3_codes
        stats[f"{codec}_pack_exact"] = float(np.array_equal(unpack(wq_np, n), codes_np))
        w_hat = lm_dequant_np(wq_np, np.array(sc_one), n, codec)
        w_ref = np.array(w_single.astype(mx.float32))
        af, bf = w_ref.reshape(-1).astype(np.float64), w_hat.reshape(-1).astype(np.float64)
        stats[f"{codec}_rt_cos"] = float(af @ bf / (np.sqrt((af @ af) * (bf @ bf)) + 1e-12))
        stats[f"{codec}_rt_rel"] = float(np.linalg.norm(af - bf) / (np.linalg.norm(af) + 1e-12))

    for e0 in range(0, n_exp, chunk_size):
        ec = min(chunk_size, n_exp - e0)
        is_nv = exp_fid_np[e0 : e0 + ec] == 7
        w = dequant_moe_side(side, e0, ec, out_f32=True)
        mx.eval(w)

        # 1. Fold RHTs into trellis experts (native NVFP4 experts are already unrotated).
        if np.all(is_nv):
            w_fold = w
        elif not np.any(is_nv):
            w_fold = fold_experts_rht(w, signs_in, signs_out)
        else:
            nv_ids = np.flatnonzero(is_nv).astype(np.int32)
            tr_ids = np.flatnonzero(~is_nv).astype(np.int32)
            w_tr = fold_experts_rht(w[mx.array(tr_ids)], signs_in, signs_out)
            order = np.concatenate([nv_ids, tr_ids])
            inv = np.empty(ec, dtype=np.int32)
            inv[order] = np.arange(ec, dtype=np.int32)
            w_fold = mx.concatenate([w[mx.array(nv_ids)], w_tr], axis=0)[mx.array(inv)]
            mx.eval(w_fold)
            del w_tr
        del w

        for eid, native, label in ((verify_tr_eid, False, "tr"), (verify_nv_eid, True, "nv")):
            if eid is not None and e0 <= eid < e0 + ec:
                _fold_check(eid, w_fold[eid - e0], native, label)

        # 2. Quantize + pack each codec subset in small expert batches (bounded peak RAM).
        for codec, wq_list, sc_list in (("lm2", lm2_wqs, lm2_scs), ("lm3", lm3_wqs, lm3_scs)):
            ids = [i for i in range(ec) if codecs[e0 + i] == codec]
            qfn = quantize_pack_lm2 if codec == "lm2" else quantize_pack_lm3
            for b0 in range(0, len(ids), quant_batch):
                sub = ids[b0 : b0 + quant_batch]
                w_sub = w_fold[mx.array(np.asarray(sub, dtype=np.int32))]
                tgt = verify_rt.get(codec)
                want_rt = tgt is not None and (tgt - e0) in sub
                if want_rt:
                    wq, sc, codes = qfn(w_sub, return_codes=True)
                    mx.eval(wq, sc, codes)
                    loc = sub.index(tgt - e0)
                    _roundtrip_check(codec, wq[loc], sc[loc], codes[loc], w_sub[loc])
                    del codes
                else:
                    wq, sc = qfn(w_sub)
                    mx.eval(wq, sc)
                wq_list.append(wq)
                sc_list.append(sc)
                del w_sub
        del w_fold
        mx.clear_cache()

    def _cat_or_placeholder(parts, dtype):
        if parts:
            out = mx.concatenate(parts, axis=0)
        else:
            out = mx.zeros((1, 1, 1), dtype=dtype)
        mx.eval(out)
        return out

    arrays = {
        "lm2_wq": _cat_or_placeholder(lm2_wqs, mx.uint32),
        "lm2_sc": _cat_or_placeholder(lm2_scs, mx.float16),
        "lm3_wq": _cat_or_placeholder(lm3_wqs, mx.uint32),
        "lm3_sc": _cat_or_placeholder(lm3_scs, mx.float16),
        "exp_meta": mx.array(exp_meta, dtype=mx.uint32),
    }
    n2 = sum(c == "lm2" for c in codecs)
    n3 = n_exp - n2
    if n2 and tuple(arrays["lm2_wq"].shape) != (n2, m, n // 16):
        raise RuntimeError(f"lm2_wq shape {arrays['lm2_wq'].shape} != {(n2, m, n // 16)}")
    if n3 and tuple(arrays["lm3_wq"].shape) != (n3, m, n * 3 // 32):
        raise RuntimeError(f"lm3_wq shape {arrays['lm3_wq'].shape} != {(n3, m, n * 3 // 32)}")
    del lm2_wqs, lm2_scs, lm3_wqs, lm3_scs
    return arrays, stats, {"lm2": n2, "lm3": n3}


# ----------------------------------------------------------------------------- Per-Layer & Base Repack


def _atomic_save_safetensors(path: Path, tensors: dict[str, Any]) -> None:
    import mlx.core as mx

    tmp = path.with_name(f".{path.stem}.tmp.safetensors")
    mx.save_safetensors(str(tmp), tensors)
    tmp.replace(path)


def repack_layer(
    layer_idx: int,
    cfg,
    weights_dir: Path,
    luts: dict[str, Any],
    fast_luts: dict[str, Any],
    st: dict[str, Any],
    out_path: Path,
    *,
    moe_bits: int = DEFAULT_MOE_BITS,
    moe_gs: int = DEFAULT_MOE_GS,
    attn_bits: int = DEFAULT_ATTN_BITS,
    attn_gs: int = DEFAULT_ATTN_GS,
    expert_chunk: int = DEFAULT_EXPERT_CHUNK,
    verify: bool = False,
    moe_codec: str = "q3",
    lm_loop_thresh: float = DEFAULT_LM_LOOP_THRESH,
    lm_once_thresh: float = DEFAULT_LM_ONCE_THRESH,
    fid_bpw: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Repack ONE physical layer (`0..23`) into `layer_{i:02d}.safetensors`.

    `moe_codec='q3'` keeps the original affine `mx.quantize` experts; `'lm_mix'`
    writes loop-aware mixed LM2_gs64 / LM3_gs128 experts (see `lm_codec_for`).
    """
    if moe_codec not in MOE_CODECS:
        raise ValueError(f"moe_codec must be one of {MOE_CODECS}, got {moe_codec!r}")
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling.kernels import rht_apply_in, rht_apply_out
    from runtime_mlx.inkling.model import PackedDecoderLayer

    t0 = time.perf_counter()
    layer = PackedDecoderLayer(layer_idx, cfg, weights_dir, luts, fast_luts, st, split=None)
    tensors: dict[str, Any] = {}
    vstats: dict[str, float] = {}

    # 1. QKV + Rel + O_Gate stage (exact order: q[3072], k[1024], v[1024], rel[384], o_gate[3072])
    expected_slices = list(QKV_SLICES.values())
    if list(layer.qkv_stage.slices) != expected_slices:
        raise RuntimeError(
            f"Layer {layer_idx} qkv_stage.slices={layer.qkv_stage.slices} != expected {expected_slices}"
        )
    w_qkv_rot = layer.qkv_stage.dequant_f16()
    mx.eval(w_qkv_rot)
    qkv_wqs, qkv_scs, qkv_bis = [], [], []
    qkv_folded_parts = [] if verify else None
    for idx, (lo, hi) in enumerate(layer.qkv_stage.slices):
        w_i = w_qkv_rot[lo:hi].astype(mx.float32)
        w_f = fold_matrix_rht(w_i, layer.qkv_stage.signs_in[idx], layer.qkv_out_rots[idx])
        mx.eval(w_f)
        if verify:
            qkv_folded_parts.append(w_f)
        wq, sc, bi = mx.quantize(w_f.astype(mx.float16), group_size=attn_gs, bits=attn_bits)
        mx.eval(wq, sc, bi)
        qkv_wqs.append(wq)
        qkv_scs.append(sc)
        qkv_bis.append(bi)
        del w_i
        if not verify:
            del w_f
    del w_qkv_rot

    if verify:
        mx.random.seed(100 + layer_idx)
        x_t = mx.random.normal((1, cfg.hidden_size)).astype(mx.float16)
        x_rot5 = fk.rht_in_2304_fast(
            x_t.astype(mx.float32),
            layer.qkv_stage.signs_in,
            n_signs=5,
            T=1,
            split_qkv=False,
            out_dtype=mx.float16,
        )
        y_ref_raw = layer.qkv_stage.matmul_rotated_f16(x_rot5, 1)
        ref_parts = []
        for idx, (lo, hi) in enumerate(layer.qkv_stage.slices):
            p_i = y_ref_raw[:, lo:hi]
            if layer.qkv_out_rots[idx] is not None:
                p_i = rht_apply_out(p_i, layer.qkv_out_rots[idx])
            ref_parts.append(p_i)
        y_ref = mx.concatenate(ref_parts, axis=-1)
        w_qkv_fold = mx.concatenate(qkv_folded_parts, axis=0)
        y_fold = x_t.astype(mx.float32) @ w_qkv_fold.T
        mx.eval(y_ref, y_fold)
        vstats["qkv_fold_cos"], vstats["qkv_fold_rel"] = _cos_and_rel(y_ref, y_fold)
        del qkv_folded_parts, w_qkv_fold

    tensors["qkv.wq"] = mx.concatenate(qkv_wqs, axis=0)
    tensors["qkv.sc"] = mx.concatenate(qkv_scs, axis=0)
    tensors["qkv.bi"] = mx.concatenate(qkv_bis, axis=0)
    mx.eval(tensors["qkv.wq"], tensors["qkv.sc"], tensors["qkv.bi"])
    del qkv_wqs, qkv_scs, qkv_bis
    if verify:
        # End-to-end: reference (rotated LAMQ) vs the quantized Q{attn_bits}_gs{attn_gs} slab.
        y_q = mx.quantized_matmul(
            x_t, tensors["qkv.wq"], tensors["qkv.sc"], tensors["qkv.bi"],
            transpose=True, group_size=attn_gs, bits=attn_bits,
        )
        mx.eval(y_q)
        vstats["qkv_q_cos"], vstats["qkv_q_rel"] = _cos_and_rel(y_ref, y_q)
        del y_ref, y_fold, y_q

    # 2. O projection (`[2304, 3072]`)
    w_o_rot = layer.o_stage.dequant_f16().astype(mx.float32)
    w_o_fold = fold_matrix_rht(w_o_rot, layer.o_stage.signs_in[0], layer.o_out_rot)
    mx.eval(w_o_fold)
    del w_o_rot
    if verify:
        mx.random.seed(200 + layer_idx)
        x_o = mx.random.normal((1, 3072)).astype(mx.float16)
        x_o_rot = rht_apply_in(x_o.astype(mx.float32), layer.o_stage.signs_in[0]).astype(mx.float16)
        y_o_ref = layer.o_stage.matmul_rotated_f16(x_o_rot, 1)
        if layer.o_out_rot is not None:
            y_o_ref = rht_apply_out(y_o_ref, layer.o_out_rot)
        y_o_fold = x_o.astype(mx.float32) @ w_o_fold.T
        mx.eval(y_o_ref, y_o_fold)
        vstats["o_fold_cos"], vstats["o_fold_rel"] = _cos_and_rel(y_o_ref, y_o_fold)
    tensors["o.wq"], tensors["o.sc"], tensors["o.bi"] = mx.quantize(
        w_o_fold.astype(mx.float16), group_size=attn_gs, bits=attn_bits
    )
    mx.eval(tensors["o.wq"], tensors["o.sc"], tensors["o.bi"])
    if verify:
        y_o_q = mx.quantized_matmul(
            x_o, tensors["o.wq"], tensors["o.sc"], tensors["o.bi"],
            transpose=True, group_size=attn_gs, bits=attn_bits,
        )
        mx.eval(y_o_q)
        vstats["o_q_cos"], vstats["o_q_rel"] = _cos_and_rel(y_o_ref, y_o_q)
    del w_o_fold
    mx.clear_cache()

    # 3. MoE experts (`gu`: [128, 2304, 2304], `dn`: [128, 2304, 1152])
    lm_counts: dict[str, dict[str, int]] = {}
    if moe_codec == "lm_mix":
        bpw = fid_bpw if fid_bpw is not None else fid_bpw_map(None)
        for side_name, side, s_in, s_out in (
            ("gu", layer.moe.gu_unified, layer.moe.gu_signs_in, layer.moe.gu_signs_out),
            ("dn", layer.moe.dn_unified, layer.moe.dn_signs_in, layer.moe.dn_signs_out),
        ):
            arrs, vs, counts = repack_moe_side_lm_mix(
                side,
                s_in,
                s_out,
                layer_idx=layer_idx,
                loop_start=cfg.loop_start,
                loop_end=cfg.loop_end,
                fid_bpw=bpw,
                loop_thresh=lm_loop_thresh,
                once_thresh=lm_once_thresh,
                chunk_size=expert_chunk,
                verify=verify,
            )
            for k, v in arrs.items():
                tensors[f"moe.{side_name}.{k}"] = v
            for k, v in vs.items():
                vstats[f"{side_name}_{k}"] = v
            lm_counts[side_name] = counts
            del arrs
            mx.clear_cache()
    else:
        _repack_moe_q3(tensors, vstats, layer, moe_bits, moe_gs, expert_chunk, verify)

    _store_layer_steering(tensors, layer)

    mx.eval(*tensors.values())
    _atomic_save_safetensors(out_path, tensors)
    nbytes = out_path.stat().st_size

    del layer, tensors
    gc.collect()
    mx.clear_cache()
    rep: dict[str, Any] = {
        "layer_idx": layer_idx,
        "bytes": nbytes,
        "seconds": time.perf_counter() - t0,
        "verify": vstats,
    }
    if lm_counts:
        rep["lm_counts"] = lm_counts
    return rep


def _repack_moe_q3(tensors, vstats, layer, moe_bits, moe_gs, expert_chunk, verify) -> None:
    """Original affine `mx.quantize` MoE repack (`moe_codec='q3'`)."""
    import mlx.core as mx

    gu_wq, gu_sc, gu_bi, gu_vs = repack_moe_side(
        layer.moe.gu_unified,
        layer.moe.gu_signs_in,
        layer.moe.gu_signs_out,
        bits=moe_bits,
        gs=moe_gs,
        chunk_size=expert_chunk,
        verify=verify,
    )
    tensors["moe.gu.wq"], tensors["moe.gu.sc"], tensors["moe.gu.bi"] = gu_wq, gu_sc, gu_bi
    for k, v in gu_vs.items():
        vstats[f"gu_{k}"] = v
    mx.clear_cache()

    dn_wq, dn_sc, dn_bi, dn_vs = repack_moe_side(
        layer.moe.dn_unified,
        layer.moe.dn_signs_in,
        layer.moe.dn_signs_out,
        bits=moe_bits,
        gs=moe_gs,
        chunk_size=expert_chunk,
        verify=verify,
    )
    tensors["moe.dn.wq"], tensors["moe.dn.sc"], tensors["moe.dn.bi"] = dn_wq, dn_sc, dn_bi
    for k, v in dn_vs.items():
        vstats[f"dn_{k}"] = v
    mx.clear_cache()


def _store_layer_steering(tensors, layer) -> None:
    """Non-quantized per-layer steering weights (norms, convs, routers, sinks, gates, AttnRes, scales)."""
    tensors["router.w"] = layer.moe.router_w
    tensors["router.bias"] = layer.moe.router_bias
    if layer.attn_in_q is not None:
        tensors["attn_in_q"] = layer.attn_in_q
    tensors["mlp_in_q"] = layer.mlp_in_q
    if layer.is_sliding:
        tensors["in_ln"] = layer.in_ln
        tensors["k_conv_w"] = layer.k_conv_w
        tensors["v_conv_w"] = layer.v_conv_w
    else:
        tensors["q_in_ln"] = layer.q_in_ln
        tensors["k_in_ln"] = layer.k_in_ln
        tensors["v_in_ln"] = layer.v_in_ln
        tensors["k_dyn_st"] = layer.k_dyn_st
        tensors["k_dyn_pr"] = layer.k_dyn_pr
        tensors["v_dyn_st"] = layer.v_dyn_st
        tensors["v_dyn_pr"] = layer.v_dyn_pr
    tensors["post_attn_ln"] = layer.post_attn_ln
    tensors["q_scale"] = layer.q_scale
    tensors["rel_scale"] = layer.rel_scale
    tensors["rel_proj"] = layer.rel_proj
    tensors["sink_w"] = layer.sink_w
    tensors["post_attn_conv_w"] = layer.post_attn_conv_w
    tensors["post_mlp_conv_w"] = layer.post_mlp_conv_w
    if layer.is_loop:
        tensors["qkv_dh3"] = layer.qkv_dh3
        tensors["qkv_dm3"] = layer.qkv_dm3
        tensors["qkv_fm3"] = layer.qkv_fm3
        tensors["mlp_dh"] = layer.mlp_dh
        tensors["mlp_dm"] = layer.mlp_dm
        tensors["mlp_fm"] = layer.mlp_fm


def repack_base(
    cfg,
    weights_dir: Path,
    luts: dict[str, Any],
    fast_luts: dict[str, Any],
    st: dict[str, Any],
    out_path: Path,
    *,
    head_bits: int = DEFAULT_HEAD_BITS,
    head_gs: int = DEFAULT_HEAD_GS,
    head_tile: int = DEFAULT_HEAD_TILE,
    verify: bool = False,
    head_codec: str = "q4",
) -> dict[str, Any]:
    """Repack `lm_head` (tiled 2048-row dequant + RHT fold), `embed` (bit-exact GPU arrays),
    and global steering tensors into `base.safetensors`.

    `head_codec='q4'`: canonical vocab order Q{head_bits}_gs{head_gs} (`lm_head.wq/sc/bi`).
    `head_codec='tiered'`: frequency-order Q4_gs128 / Q3_gs128 / LM2_gs64 slabs (`lm_head.t*`).
    """
    if head_codec not in HEAD_CODECS:
        raise ValueError(f"head_codec must be one of {HEAD_CODECS}, got {head_codec!r}")
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling.fast_kernels import rht_out_2304_fast
    from runtime_mlx.inkling.model import PackedEmbed, PackedLMHead
    from .shortlist import rebase

    t0 = time.perf_counter()
    tensors: dict[str, Any] = {}
    vstats: dict[str, float] = {}

    # 1. Global steering weights
    tensors["final_in_q"] = st["model.final_input.query"].astype(mx.float32)
    tensors["final_norm_w"] = st["model.norm.weight"].astype(mx.float32)
    tensors["message_in_q"] = st["model.message_input.query"].astype(mx.float32)

    # 2. Bit-exact PackedEmbed GPU arrays (~218 MB, preserves 8-bit frequent-token buckets)
    embed = PackedEmbed(
        weights_dir,
        luts,
        st["model.embed_tokens.embed_norm.weight"],
        cfg.rms_norm_eps,
    )
    if not embed._fast:
        raise RuntimeError("fast_repack requires fast 2304-dim PackedEmbed")
    tensors["embed.norm_w"] = embed.embed_norm_w
    tensors["embed.inv_order"] = embed.inv_order_mx
    tensors["embed.gpu_codes"] = embed.gpu_codes
    tensors["embed.gpu_scales"] = embed.gpu_scales
    tensors["embed.gpu_levels"] = embed.gpu_levels
    tensors["embed.gpu_signs_all"] = embed.gpu_signs_all
    tensors["embed.gpu_b_hi"] = embed.gpu_b_hi
    tensors["embed.gpu_b_dims"] = embed.gpu_b_dims
    tensors["embed.gpu_bit_offsets"] = embed.gpu_bit_offsets
    embed_nb = int(embed.nb)
    del embed
    gc.collect()
    mx.clear_cache()

    # 3. Tiled `lm_head`: dequant 2048 rows at a time -> fold bucket signs_in -> Q4 -> un-permute to [0..200057]
    head = PackedLMHead(
        weights_dir,
        luts,
        fast_luts,
        cfg.final_logit_softcapping,
        cfg.hidden_size,
        codec="full",
    )
    if not head._fast:
        raise RuntimeError("fast_repack requires fast 2304-dim PackedLMHead")
    stage = head.stage
    dims = stage.dims.reshape(-1, 8).tolist()
    tile = copy.copy(stage)
    tile.n_mats = 1
    bucket_ends = [int(hi) for _, hi in stage.slices]
    vocab_size = int(head.vocab_size)

    def folded_tiles():
        """Yield `(begin, end, w_fold float32[end - begin, H])` in frequency (ordered) rows."""
        for b, (lo, hi) in enumerate(stage.slices):
            signs_b = stage.signs_in[b : b + 1]
            for begin in range(lo, hi, head_tile):
                end = min(begin + head_tile, hi)
                cnt = end - begin
                tile.dims = mx.array(rebase(dims[b], begin - lo, cnt), dtype=mx.uint32)
                tile.total_out = cnt
                w_tile = tile.dequant_f16()
                w_fold = rht_out_2304_fast(
                    w_tile.astype(mx.float32), signs_b, mx.zeros((cnt,), dtype=mx.uint32)
                )
                mx.eval(w_fold)
                del w_tile
                yield begin, end, w_fold
            mx.clear_cache()

    if head_codec == "tiered":
        head_report = _repack_head_tiered(
            tensors, vstats, head, folded_tiles(), bucket_ends, vocab_size, cfg.hidden_size, verify
        )
    else:
        head_report = _repack_head_q4(
            tensors, vstats, head, folded_tiles(), cfg.hidden_size, head_bits, head_gs, verify
        )
    del head, stage, tile
    gc.collect()
    mx.clear_cache()

    mx.eval(*tensors.values())
    _atomic_save_safetensors(out_path, tensors)
    nbytes = out_path.stat().st_size

    del tensors
    gc.collect()
    mx.clear_cache()
    return {
        "bytes": nbytes,
        "seconds": time.perf_counter() - t0,
        "embed_nb": embed_nb,
        "lm_head_vocab_size": vocab_size,
        "lm_head_bucket_ends": bucket_ends,
        "verify": vstats,
        **head_report,
    }


def _repack_head_q4(tensors, vstats, head, tiles, hidden: int, head_bits: int, head_gs: int, verify: bool) -> dict:
    """Legacy canonical-order affine lm_head (`lm_head.wq/sc/bi` + `lm_head.bucket_order`)."""
    import mlx.core as mx

    wqs, scs, bis = [], [], []
    for _, _, w_fold in tiles:
        wq, sc, bi_q = mx.quantize(w_fold.astype(mx.float16), group_size=head_gs, bits=head_bits)
        mx.eval(wq, sc, bi_q)
        wqs.append(wq)
        scs.append(sc)
        bis.append(bi_q)
        del w_fold

    wq_ord = mx.concatenate(wqs, axis=0)
    sc_ord = mx.concatenate(scs, axis=0)
    bi_ord = mx.concatenate(bis, axis=0)
    mx.eval(wq_ord, sc_ord, bi_ord)
    del wqs, scs, bis

    # Un-permute rows back to canonical vocab order `[0..200057]`!
    # `head.inv_order[v] = o` where `head.order_np[o] == v`.
    inv_order = head.inv_order
    wq_canon = wq_ord[inv_order]
    sc_canon = sc_ord[inv_order]
    bi_canon = bi_ord[inv_order]
    mx.eval(wq_canon, sc_canon, bi_canon)
    del wq_ord, sc_ord, bi_ord

    if verify:
        mx.random.seed(999)
        x_h = mx.random.normal((1, 1, hidden)).astype(mx.float32)
        y_ref = head.ordered_logits(x_h)[0, 0][inv_order]
        y_q = mx.quantized_matmul(
            x_h.reshape(1, hidden).astype(mx.float16),
            wq_canon,
            sc_canon,
            bi_canon,
            transpose=True,
            group_size=head_gs,
            bits=head_bits,
        )[0].astype(mx.float32)
        mx.eval(y_ref, y_q)
        vstats["lm_head_q_cos"], vstats["lm_head_q_rel"] = _cos_and_rel(y_ref, y_q)

    tensors["lm_head.wq"] = wq_canon
    tensors["lm_head.sc"] = sc_canon
    tensors["lm_head.bi"] = bi_canon
    tensors["lm_head.bucket_order"] = head.order_mx
    return {"head_codec": "q4"}


def _tier_placeholder(cols: int, dtype):
    """1-row zero slab standing in for an empty tier (Metal never binds a 0-byte buffer)."""
    import mlx.core as mx

    return mx.zeros((1, cols), dtype=dtype)


def _repack_head_tiered(tensors, vstats, head, tiles, bucket_ends, vocab_size: int, hidden: int, verify: bool) -> dict:
    """Frequency-order tiered lm_head: rows `[0, t0)` Q4_gs128, `[t0, t1)` Q3_gs128, `[t1, V)` LM2_gs64."""
    import mlx.core as mx

    t0_end, t1_end, V = head_tier_ends(bucket_ends, vocab_size)
    ends = (t0_end, t1_end, V)
    specs = (  # (prefix, quantize fn, (wq cols, sc cols))
        ("t0", lambda w: mx.quantize(w.astype(mx.float16), group_size=HEAD_T0_GS, bits=HEAD_T0_BITS),
         (hidden * HEAD_T0_BITS // 32, hidden // HEAD_T0_GS)),
        ("t1", lambda w: mx.quantize(w.astype(mx.float16), group_size=HEAD_T1_GS, bits=HEAD_T1_BITS),
         (hidden * HEAD_T1_BITS // 32, hidden // HEAD_T1_GS)),
        ("t2", lambda w: quantize_pack_lm2(w, HEAD_T2_GS), (hidden // 16, hidden // HEAD_T2_GS)),
    )
    parts: list[list[tuple]] = [[], [], []]
    for begin, end, w_fold in tiles:
        lo = 0
        for ti, hi in enumerate(ends):  # split tiles that straddle a tier boundary
            a, b = max(begin, lo), min(end, hi)
            if a < b:
                q = specs[ti][1](w_fold[a - begin : b - begin])
                mx.eval(*q)
                parts[ti].append(q)
            lo = hi
        del w_fold

    tiers = []
    for ti, (prefix, _, (wq_cols, sc_cols)) in enumerate(specs):
        names = ("wq", "sc", "bi")[: 2 if prefix == "t2" else 3]
        if parts[ti]:
            arrs = tuple(mx.concatenate(g, axis=0) for g in zip(*parts[ti]))
        else:
            arrs = (_tier_placeholder(wq_cols, mx.uint32), *(_tier_placeholder(sc_cols, mx.float16) for _ in names[1:]))
        mx.eval(*arrs)
        rows = ends[ti] - (ends[ti - 1] if ti else 0)
        if parts[ti] and int(arrs[0].shape[0]) != rows:
            raise RuntimeError(f"lm_head {prefix} has {arrs[0].shape[0]} rows, expected {rows}")
        for nm, arr in zip(names, arrs):
            tensors[f"lm_head.{prefix}.{nm}"] = arr
        tiers.append(arrs)
    del parts

    order = np.asarray(head.order_np, dtype=np.int32).reshape(-1)
    if order.size != V:
        raise RuntimeError(f"lm_head order has {order.size} rows, expected {V}")
    inv = np.empty(V, dtype=np.int32)
    inv[order] = np.arange(V, dtype=np.int32)
    tensors["lm_head.order"] = mx.array(order)
    tensors["lm_head.inv_order"] = mx.array(inv)
    tensors["lm_head.bucket_order"] = mx.array(order)
    tensors["lm_head.tier_ends"] = mx.array(np.asarray(ends, dtype=np.int32))

    if verify:
        mx.random.seed(999)
        x_h = mx.random.normal((1, 1, hidden)).astype(mx.float32)
        x16 = x_h.reshape(1, hidden).astype(mx.float16)
        y_ref = head.ordered_logits(x_h)[0, 0].astype(mx.float32)
        y_parts = []
        for ti, arrs in enumerate(tiers):
            lo, hi = (ends[ti - 1] if ti else 0), ends[ti]
            if hi == lo:
                continue
            if ti < 2:
                bits, gs = ((HEAD_T0_BITS, HEAD_T0_GS), (HEAD_T1_BITS, HEAD_T1_GS))[ti]
                y_t = mx.quantized_matmul(x16, *arrs, transpose=True, group_size=gs, bits=bits)[0]
            else:
                y_t = (x16 @ lm2_dequant_mx(*arrs, gs=HEAD_T2_GS).T)[0]
            y_t = y_t.astype(mx.float32)
            mx.eval(y_t)
            vstats[f"lm_head_t{ti}_cos"], vstats[f"lm_head_t{ti}_rel"] = _cos_and_rel(y_ref[lo:hi], y_t)
            y_parts.append(y_t)
        y_q = mx.concatenate(y_parts, axis=0)
        mx.eval(y_ref, y_q)
        vstats["lm_head_q_cos"], vstats["lm_head_q_rel"] = _cos_and_rel(y_ref, y_q)
    return {"head_codec": "tiered", "head_tier_ends": list(ends)}


def head_meta_fields(head_codec: str, head_bits: int, head_gs: int, tier_ends=None) -> dict[str, Any]:
    """`meta.json` fields describing the lm_head codec."""
    if head_codec == "q4":
        return {"head_codec": "q4", "head_bits": int(head_bits), "head_gs": int(head_gs)}
    return {
        "head_codec": "tiered",
        "head_bits": HEAD_T0_BITS,
        "head_gs": HEAD_T0_GS,
        "head_tier_ends": [int(e) for e in (tier_ends or [])],
        "head_t0_bits": HEAD_T0_BITS,
        "head_t0_gs": HEAD_T0_GS,
        "head_t1_bits": HEAD_T1_BITS,
        "head_t1_gs": HEAD_T1_GS,
        "head_t2_gs": HEAD_T2_GS,
    }


def repack_all(
    weights_dir: Path,
    out_dir: Path,
    *,
    moe_bits: int = DEFAULT_MOE_BITS,
    moe_gs: int = DEFAULT_MOE_GS,
    attn_bits: int = DEFAULT_ATTN_BITS,
    attn_gs: int = DEFAULT_ATTN_GS,
    head_bits: int = DEFAULT_HEAD_BITS,
    head_gs: int = DEFAULT_HEAD_GS,
    expert_chunk: int = DEFAULT_EXPERT_CHUNK,
    head_tile: int = DEFAULT_HEAD_TILE,
    layers: list[int] | None = None,
    skip_base: bool = False,
    resume: bool = False,
    verify: bool = False,
    moe_codec: str = "q3",
    lm_loop_thresh: float = DEFAULT_LM_LOOP_THRESH,
    lm_once_thresh: float = DEFAULT_LM_ONCE_THRESH,
    head_codec: str = "q4",
) -> dict[str, Any]:
    """Stream-repack the full Inkling-2-Mini checkpoint into `out_dir`."""
    if moe_codec not in MOE_CODECS:
        raise ValueError(f"moe_codec must be one of {MOE_CODECS}, got {moe_codec!r}")
    if head_codec not in HEAD_CODECS:
        raise ValueError(f"head_codec must be one of {HEAD_CODECS}, got {head_codec!r}")
    _ensure_upstream()
    import mlx.core as mx
    from runtime_mlx.inkling.fast_kernels import build_fast_luts
    from runtime_mlx.inkling.model import Inkling2Config
    from runtime_mlx.inkling.split import load_luts

    weights_dir = Path(weights_dir)
    out_dir = Path(out_dir)
    if weights_dir.resolve() == out_dir.resolve():
        raise ValueError("Refusing to write into source weights directory (must be read-only)")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Bound allocator cache so freed float32 dequant buffers are returned immediately.
    mx.set_cache_limit(64 * 1024 * 1024)

    cfg = Inkling2Config.from_json(weights_dir / "config.json")
    manifest_path = weights_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    shutil.copy2(weights_dir / "config.json", out_dir / "config.json")

    luts = load_luts(weights_dir)
    fast_luts = build_fast_luts(luts)
    st = dict(mx.load(str(weights_dir / "steering.safetensors")))

    fid_bpw = fid_bpw_map(manifest)
    target_layers = list(range(cfg.num_hidden_layers)) if layers is None else [int(i) for i in layers]
    t_total = time.perf_counter()
    layer_reports: list[dict[str, Any]] = []
    total_layer_bytes = 0

    for i in target_layers:
        lp = out_dir / f"layer_{i:02d}.safetensors"
        if resume and lp.exists() and lp.stat().st_size > 0:
            hdr = _safetensors_header(lp)
            has_lm = "moe.gu.exp_meta" in hdr
            if has_lm != (moe_codec == "lm_mix"):
                raise RuntimeError(
                    f"--resume: {lp.name} was written with moe_codec="
                    f"{'lm_mix' if has_lm else 'q3'}, but this run uses {moe_codec!r}"
                )
            want = [cfg.hidden_size * attn_bits // 32, cfg.hidden_size // attn_gs]
            got = [hdr.get(k, {}).get("shape", [0, 0])[-1] for k in ("qkv.wq", "qkv.sc")]
            if got != want:
                raise RuntimeError(
                    f"--resume: {lp.name} qkv (wq, sc) cols {got} != {want} for attn Q{attn_bits}_gs{attn_gs}"
                )
            sz = lp.stat().st_size
            total_layer_bytes += sz
            print(f"[layer {i:02d}/{cfg.num_hidden_layers - 1:02d}] skipped (resume, {sz / 1e6:.1f} MB)", flush=True)
            continue
        rep = repack_layer(
            i,
            cfg,
            weights_dir,
            luts,
            fast_luts,
            st,
            lp,
            moe_bits=moe_bits,
            moe_gs=moe_gs,
            attn_bits=attn_bits,
            attn_gs=attn_gs,
            expert_chunk=expert_chunk,
            verify=verify,
            moe_codec=moe_codec,
            lm_loop_thresh=lm_loop_thresh,
            lm_once_thresh=lm_once_thresh,
            fid_bpw=fid_bpw,
        )
        layer_reports.append(rep)
        total_layer_bytes += rep["bytes"]
        vmsg = ""
        if "lm_counts" in rep:
            vmsg += "  " + " ".join(
                f"{s}:lm2={c['lm2']}/lm3={c['lm3']}" for s, c in rep["lm_counts"].items()
            )
        if rep["verify"]:
            vmsg += "  " + " ".join(
                f"{k}={v:.6f}"
                for k, v in rep["verify"].items()
                if k.endswith("_cos") or k.endswith("_pack_exact")
            )
        print(
            f"[layer {i:02d}/{cfg.num_hidden_layers - 1:02d}] "
            f"{rep['bytes'] / 1e6:6.1f} MB  {rep['seconds']:5.2f}s{vmsg}",
            flush=True,
        )

    base_path = out_dir / "base.safetensors"
    base_report: dict[str, Any] = {}
    if not skip_base:
        if resume and base_path.exists() and base_path.stat().st_size > 0:
            has_tiered = "lm_head.t0.wq" in _safetensors_keys(base_path)
            if has_tiered != (head_codec == "tiered"):
                raise RuntimeError(
                    f"--resume: {base_path.name} was written with head_codec="
                    f"{'tiered' if has_tiered else 'q4'}, but this run uses {head_codec!r}"
                )
            head_meta = json.loads((weights_dir / "head_meta.json").read_text())
            ends = []
            acc = 0
            for bm in head_meta:
                acc += int(bm["rows"])
                ends.append(acc)
            embed_meta = json.loads((weights_dir / "embed_meta.json").read_text())
            base_report = {
                "bytes": base_path.stat().st_size,
                "seconds": 0.0,
                "embed_nb": len(embed_meta),
                "lm_head_vocab_size": acc,
                "lm_head_bucket_ends": ends,
                "verify": {},
            }
            if head_codec == "tiered":
                base_report["head_tier_ends"] = list(head_tier_ends(ends, acc))
            print(f"[base] skipped (resume, {base_report['bytes'] / 1e6:.1f} MB)", flush=True)
        else:
            base_report = repack_base(
                cfg,
                weights_dir,
                luts,
                fast_luts,
                st,
                base_path,
                head_bits=head_bits,
                head_gs=head_gs,
                head_tile=head_tile,
                verify=verify,
                head_codec=head_codec,
            )
            vmsg = ""
            if base_report["verify"]:
                vmsg = "  " + " ".join(f"{k}={v:.6f}" for k, v in base_report["verify"].items())
            print(
                f"[base] {base_report['bytes'] / 1e6:6.1f} MB  {base_report['seconds']:5.2f}s{vmsg}",
                flush=True,
            )

    meta: dict[str, Any] = {
        "format": format_version(moe_codec, head_codec, attn_bits),
        "source_format": manifest.get("format", "unknown"),
        "source_weights_dir": str(weights_dir),
        "num_hidden_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "vocab_size": cfg.vocab_size,
        "unpadded_vocab_size": cfg.unpadded_vocab_size,
        "moe_bits": moe_bits,
        "moe_gs": moe_gs,
        "attn_bits": attn_bits,
        "attn_gs": attn_gs,
        **head_meta_fields(head_codec, head_bits, head_gs, base_report.get("head_tier_ends")),
        "embed_nb": base_report.get("embed_nb", 8),
        "lm_head_bucket_ends": base_report.get("lm_head_bucket_ends", []),
        "qkv_slices": {k: list(v) for k, v in QKV_SLICES.items()},
        "base_file": "base.safetensors",
        "layer_files": [f"layer_{i:02d}.safetensors" for i in range(cfg.num_hidden_layers)],
        "total_bytes": total_layer_bytes + int(base_report.get("bytes", 0)),
        "repack_seconds": time.perf_counter() - t_total,
    }
    if moe_codec == "lm_mix":
        meta.update(
            moe_codec="lm_mix",
            lm2_gs=LM2_GS,
            lm3_gs=LM3_GS,
            lm_loop_thresh=float(lm_loop_thresh),
            lm_once_thresh=float(lm_once_thresh),
        )
        counts = {r["layer_idx"]: r["lm_counts"] for r in layer_reports if "lm_counts" in r}
        if counts:
            meta["lm_counts"] = {f"{k:02d}": v for k, v in sorted(counts.items())}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"Done: {meta['total_bytes'] / 1e9:.2f} GB written to {out_dir} in {meta['repack_seconds']:.1f}s",
        flush=True,
    )
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stream-repack LookAtMyQuant Inkling-2-Mini weights into zero-RHT ALU-unpacked MLX weights."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=LOCAL / "weights",
        help="Read-only LookAtMyQuant weights directory (default: .local/weights)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=LOCAL / "weights_fast",
        help="Output directory for repacked fast weights (default: .local/weights_fast)",
    )
    parser.add_argument(
        "--moe-codec",
        choices=list(MOE_CODECS),
        default=DEFAULT_MOE_CODEC,
        help="MoE expert codec: 'lm_mix' (loop-aware LM2_gs64/LM3_gs128, default) or "
        "'q3' (affine --moe-bits/--moe-gs, original format)",
    )
    parser.add_argument(
        "--lm-loop-thresh",
        type=float,
        default=DEFAULT_LM_LOOP_THRESH,
        help="lm_mix: loop-layer experts with original bpw <= this use LM2_gs64 (else LM3_gs128)",
    )
    parser.add_argument(
        "--lm-once-thresh",
        type=float,
        default=DEFAULT_LM_ONCE_THRESH,
        help="lm_mix: outer-layer experts with original bpw <= this use LM2_gs64 (else LM3_gs128)",
    )
    parser.add_argument("--moe-bits", type=int, default=DEFAULT_MOE_BITS, choices=(2, 3, 4, 6, 8))
    parser.add_argument("--moe-gs", type=int, default=DEFAULT_MOE_GS, choices=(32, 64, 128))
    parser.add_argument("--attn-bits", type=int, default=DEFAULT_ATTN_BITS, choices=(2, 3, 4, 6, 8))
    parser.add_argument("--attn-gs", type=int, default=DEFAULT_ATTN_GS, choices=(32, 64, 128))
    parser.add_argument(
        "--head-codec",
        choices=list(HEAD_CODECS),
        default=DEFAULT_HEAD_CODEC,
        help="lm_head codec: 'tiered' (frequency-order Q4_gs128 / Q3_gs128 / LM2_gs64, default) "
        "or 'q4' (canonical-order --head-bits/--head-gs, original format)",
    )
    parser.add_argument("--head-bits", type=int, default=DEFAULT_HEAD_BITS, choices=(2, 3, 4, 6, 8),
                        help="--head-codec q4 only")
    parser.add_argument("--head-gs", type=int, default=DEFAULT_HEAD_GS, choices=(32, 64, 128),
                        help="--head-codec q4 only")
    parser.add_argument("--expert-chunk", type=int, default=DEFAULT_EXPERT_CHUNK)
    parser.add_argument("--head-tile", type=int, default=DEFAULT_HEAD_TILE)
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Optional comma-separated layer indices to repack (e.g. '0,5,6')",
    )
    parser.add_argument("--skip-base", action="store_true", help="Skip base.safetensors (embed + lm_head)")
    parser.add_argument("--resume", action="store_true", help="Skip already-repacked layer/base files")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify pre-quantization RHT folding cosine similarity (> 0.9999) per layer",
    )
    args = parser.parse_args(argv)
    layers = (
        [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        if args.layers is not None
        else None
    )
    repack_all(
        args.weights,
        args.out,
        moe_bits=args.moe_bits,
        moe_gs=args.moe_gs,
        attn_bits=args.attn_bits,
        attn_gs=args.attn_gs,
        head_bits=args.head_bits,
        head_gs=args.head_gs,
        expert_chunk=args.expert_chunk,
        head_tile=args.head_tile,
        layers=layers,
        skip_base=args.skip_base,
        resume=args.resume,
        verify=args.verify,
        moe_codec=args.moe_codec,
        lm_loop_thresh=args.lm_loop_thresh,
        lm_once_thresh=args.lm_once_thresh,
        head_codec=args.head_codec,
    )


if __name__ == "__main__":
    main()
