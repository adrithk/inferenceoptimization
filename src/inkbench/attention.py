"""Run serial attention for many verification rows in one grid on the M5.

Reuses LookAtMyQuant's pinned FP16 forward and split-K merge (UPSTREAM-LICENSE).
Keep the order of keys and all reductions identical to one query at a time.
Branching proposals use a tiny logical-to-physical address table for the suffix.
"""

from functools import lru_cache
from types import SimpleNamespace

from .invariant import bind_operations


def ancestry(paths):
    """One row per query: depth, then physical offsets of the causal suffix."""
    if not any(paths):
        return None
    rows = []
    width = len(paths)
    for i, path in enumerate(paths):
        p = list(range(i + 1)) if path is None else path
        if not p or p[0] != 0 or p[-1] != i or p != sorted(set(p)):
            raise ValueError("invalid ancestor order")
        rows.extend([len(p) - 1, *p, *([0] * (width - len(p)))])
    return rows


def partitions(active, sliding):
    """Mirror the pinned one-token dispatcher. Zero selects the short-context kernel."""
    span = min(active, 1025) if sliding else active
    if span < 256:
        return 0
    if span < 2048:
        return 4
    if span < 8192:
        return 8
    if span < 32768:
        return 16
    if span < 131072:
        return 32
    return 64


def adapted(kw, split, tree):
    """Adjust only the row dimension and addresses. Fail closed on a changed kernel."""
    source = kw["source"]

    def replace(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise RuntimeError(f"attention kernel changed at {old!r}")
        source = source.replace(old, new)

    if split:
        # Z before the split-K merge indexes an independent copy of the T=1 grid.
        source = "const uint t = threadgroup_position_in_grid.z;\n" + source
        source = "const uint T = meta[0];\n" + source
        replace("q + (ulong)h * 128u", "q + ((ulong)t * 24u + h) * 128u")
        replace("rel_st + (ulong)h * 16u", "rel_st + ((ulong)t * 24u + h) * 16u")
        replace("(ulong)split_id * 24u + h", "((ulong)split_id * T + t) * 24u + h", 3)
        replace("const uint q_pos = meta[3];", "const uint q_pos = meta[3] + t;")
    args = list(kw["input_names"])
    if tree:
        args.append("ancestors")
        # The prefix is in storage order. Only keys at or after the current
        # anchor need indirection. j, dist and the split boundaries stay logical.
        replace(
            "const uint q_pos = meta[3] + t;",
            """
    const uint row = t * (T + 1u);
    const uint prior = meta[3] - kv_start;
    const uint q_pos = meta[3] + ancestors[row];""",
        )
        if split:
            replace("Kp + (ulong)(tile0 + r) * 128u", "Kp + (ulong)physical * 128u")
            replace("Vp + (ulong)(tile0 + r) * 128u", "Vp + (ulong)physical * 128u")
            replace(
                "tg_k[r * 32u + lane] =",
                """
                const uint logical = tile0 + r;
                const uint physical = logical < prior ? logical
                    : prior + ancestors[row + 1u + (logical - prior)];
                tg_k[r * 32u + lane] =""",
            )
        else:
            replace("Kp + (ulong)j * 128u", "Kp + (ulong)physical * 128u")
            replace("Vp + (ulong)j * 128u", "Vp + (ulong)physical * 128u")
            replace(
                "const uint dist = q_pos - (kv_start + j);",
                """
        const uint dist = q_pos - (kv_start + j);
        const uint physical = j < prior ? j : prior + ancestors[row + 1u + (j - prior)];""",
            )
    return dict(
        kw,
        name=kw["name"] + ("_path" if tree else "_rows"),
        input_names=args,
        source=source,
    )


@lru_cache(maxsize=4)
def kernel(split, tree):
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    if not split and not tree:
        return fk._make_gqa_relpos_sdpa_kernel(False, kv_fp8=False)
    capture = SimpleNamespace(fast=SimpleNamespace(metal_kernel=lambda **kw: kw))
    if split:
        builder = bind_operations(fk._build_gqa_fused_sdpa_kernel, mx=capture)
        generate = bind_operations(
            fk._make_gqa_fused_sdpa_kernel.__wrapped__,
            _build_gqa_fused_sdpa_kernel=builder,
        )
        spec = generate(tree_mode=False, kv_mode="fp16", t_cap=1, split_k=True)
    else:
        generate = bind_operations(
            fk._make_gqa_relpos_sdpa_kernel.__wrapped__, mx=capture
        )
        spec = generate(tree_mode=False, kv_fp8=False)
    return mx.fast.metal_kernel(**adapted(spec, split, tree))


def attention(
    q,
    kv,
    rel,
    rel_proj,
    q_in,
    sinks,
    width,
    length,
    start,
    position,
    capacity,
    sliding,
    table,
    splits,
):
    """All rows in the block have the same split count, even with sliding attention."""
    import mlx.core as mx
    from runtime_mlx.inkling import fast_kernels as fk

    invoke = kernel(splits > 0, table is not None)
    inputs = [q.reshape(-1), kv.reshape(-1), rel.reshape(-1), rel_proj.reshape(-1)]
    final = [q_in.reshape(-1), sinks.reshape(-1)]
    if not splits:
        inputs.extend(final)
    inputs.append(
        fk._u32(width, length, start, position, capacity, int(sliding), splits)
    )
    if table is not None:
        inputs.append(table)
    if splits:
        parts = invoke(
            inputs=inputs,
            grid=(128, 8 * splits, width),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (splits, width, 24),
                (splits, width, 24),
                (splits, width, 24, 128),
            ],
            output_dtypes=[mx.float32] * 3,
        )
        inputs = [*(x.reshape(-1) for x in parts), *final, fk._u32(width, splits)]
        invoke = fk._make_gqa_splitk_reduce_kernel()
    return invoke(
        inputs=inputs,
        grid=(128, 24 * width, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(width, 3072)],
        output_dtypes=[mx.float32],
    )[0]
