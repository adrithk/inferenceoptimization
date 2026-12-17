"""Exact Metal dot products for the packed M5 attention projections.

Uses LookAtMyQuant's pinned format decoders and stage layout (UPSTREAM-LICENSE).
Each group of 16 lanes produces one row. A grid plane covers up to eight tokens.
"""

from functools import lru_cache
from types import SimpleNamespace

from .invariant import bind_operations, dense_rows

SIMDGROUPS = 2
LANES = 16
ROWS = 32 * SIMDGROUPS // LANES


def tile_size(width):
    if not 3 <= width <= 32:
        raise ValueError("expected 3–32 verification positions")
    return 4 if width <= 4 else 8


def vector(fid, n, t, m, lanes, rps):
    if (m, lanes, rps) != (ROWS, LANES, 1) or n not in (2304, 3072) or t not in (4, 8):
        raise ValueError("unexpected projection geometry")
    lut = f"lut{fid}" if 3 <= fid <= 5 else "levels"
    # Preserve the single-row order of chunks, float4 FMAs and the lane reduction.
    # Avoid an array of T x 4 expanded activation vectors. Keep the decoded chunk
    # live and consume one token at a time. A tail reads its last legal token and
    # discards padded lanes at the store, so no input padding or copy is required.
    return f"""
        const uint base = part * {t}u;
        const uint lane = tid % 16u;
        const uint row = block * {m}u + tid / 16u;
        const uint rid = min(row, rows - 1u);
        float4 acc[{t}] = {{}};
        for (uint c = lane; c < {n // 16}u; c += 16u) {{
            Chunk w = unpack{fid}(code + ulong(rid) * wpr, c, tab, {lut});
            #pragma unroll
            for (uint u = 0; u < {t}u; ++u) {{
                uint pos = min(base + u, tokens - 1u);
                device const half4 *xp = (device const half4 *)(xin + pos * {n}u + 16u * c);
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    acc[u] = fma(float4(w.q[j]), float4(xp[j]), acc[u]);
            }}
        }}
        #pragma unroll
        for (uint u = 0; u < {t}u; ++u) {{
            float4 a = acc[u];
            float v = (a.x + a.y) + (a.z + a.w);
            v += simd_shuffle_xor(v, 8u);
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
            if (lane == 0 && row < rows && base + u < tokens)
                y[ulong(base + u) * width + out0 + row] = v * float(scale[row]);
        }}
    """


@lru_cache(maxsize=96)
def kernel(n, fids, tile):
    import mlx.core as mx
    from runtime_mlx.inkling import specevolve_kernels as se

    capture = SimpleNamespace(fast=SimpleNamespace(metal_kernel=lambda **kw: kw))
    build = bind_operations(se._ds_kernel.__wrapped__, mx=capture, _ds_vector=vector)
    # With limit=0 each grid block owns exactly one group of rows.
    spec = build("dot", n, fids, ROWS, tile, 0, SIMDGROUPS, LANES, 1, 0, 1)
    if "part=threadgroup_position_in_grid.z" not in spec["source"]:
        raise RuntimeError("pinned dense stage changed its grid layout")
    spec["name"] += "_row_tile"
    return mx.fast.metal_kernel(**spec)


def eligible(stage):
    return (
        stage._use_evolved
        and not stage._matrix_luts
        and stage.total_out < 32768
        and stage.n in (2304, 3072)
    )


def project(stage, x, width):
    if width <= 2 or not eligible(stage):
        return dense_rows(stage, x, width)
    import mlx.core as mx
    from runtime_mlx.inkling import specevolve_kernels as se

    if x.size != stage.n_mats * width * stage.n or x.dtype != mx.float16:
        raise ValueError("unexpected rotated inputs")
    tile = tile_size(width)
    blocks = sum((hi - lo + ROWS - 1) // ROWS for lo, hi in stage._slices_tuple)
    args = [
        x.reshape(-1),
        stage.codes,
        stage.scales,
        stage.levels,
        stage.dims,
        se._ds_meta(stage.total_out, stage.n_mats, width),
    ]
    args.extend(stage.fast_luts[se._DS_LUT[f]] for f in stage.fids if f < 7)
    nt = 32 * SIMDGROUPS
    return kernel(stage.n, stage.fids, tile)(
        inputs=args,
        grid=(blocks * nt, 1, (width + tile - 1) // tile),
        threadgroup=(nt, 1, 1),
        output_shapes=[(width, stage.total_out)],
        output_dtypes=[mx.float32],
    )[0]
