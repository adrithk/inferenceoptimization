"""Bound scratch space for constructing DSpark's 4-bit proposal head."""

import copy
import gc
import hashlib
import time

from . import LOCAL, host
from .engine import ALLOCATOR_CACHE_BYTES, check_assets

ROWS = 2048


def rebase(dims, start, count):
    """Select contiguous rows in one packed bucket, writing from output row 0."""
    fid, rows, stride, codes, scales, levels, _, index = dims
    if start < 0 or count <= 0 or start + count > rows:
        raise ValueError("tile exceeds packed bucket")
    return [
        fid,
        count,
        stride,
        codes + start * stride,
        scales + start,
        levels,
        0,
        index,
    ]


def build(head, shortlist_ids, rows=ROWS):
    """Fill the pinned runtime's ordinary cache without expanding the whole head."""
    import mlx.core as mx
    import numpy as np
    from runtime_mlx.inkling.fast_kernels import rht_out_2304_fast

    key = head._shortlist_key(5, 4, shortlist_ids)
    if key in head._draft_cache:
        return head._draft_cache[key]
    if rows <= 0 or not head._fast or head.codec != "full":
        raise ValueError("requires a full packed head and a positive tile size")
    stage = head.stage
    if shortlist_ids is None:
        selected = np.arange(stage.slices[min(5, head.nb) - 1][1], dtype=np.int32)
    else:
        ids = np.asarray(shortlist_ids, dtype=np.int32).reshape(-1)
        mapped = head._vocab_to_ord_np[ids[(ids >= 0) & (ids < head.vocab_size)]]
        selected = np.unique(mapped[mapped >= 0])
    if not selected.size:
        raise ValueError("no valid proposal IDs")
    dims = stage.dims.reshape(-1, 8).tolist()
    tile = copy.copy(stage)
    tile.n_mats = 1
    pieces = []
    for bucket, (lo, hi) in enumerate(stage.slices):
        for begin in range(lo, hi, rows):
            end = min(begin + rows, hi)
            sel = selected[(selected >= begin) & (selected < end)]
            if not sel.size:
                continue
            spec = rebase(dims[bucket], begin - lo, end - begin)
            tile.dims = mx.array(spec, mx.uint32)
            tile.total_out = end - begin
            weights = tile.dequant_f16()
            if sel.size != tile.total_out:
                weights = weights[mx.array(sel - begin, mx.int32)]
            rotated = rht_out_2304_fast(
                weights.astype(mx.float32),
                stage.signs_in[bucket : bucket + 1],
                mx.zeros((sel.size,), mx.uint32),
            )
            packed = mx.quantize(rotated.astype(mx.float16), group_size=64, bits=4)
            mx.eval(*packed)
            pieces.append(packed)
            del weights, rotated
    values = tuple(mx.concatenate(group, axis=0) for group in zip(*pieces))
    order = mx.array(head.order_np[selected].astype(np.int32))
    mx.eval(*values, order)
    head._draft_cache[key] = (*values, order, 4)
    return head._draft_cache[key]


def measure():
    import mlx.core as mx
    import numpy as np
    from runtime_mlx.inkling.fast_kernels import build_fast_luts
    from runtime_mlx.inkling.model import PackedLMHead
    from runtime_mlx.inkling.split import load_luts
    from safetensors import safe_open

    check_assets()
    mx.set_cache_limit(ALLOCATOR_CACHE_BYTES)
    path = LOCAL / "weights"
    luts = load_luts(path)
    head = PackedLMHead(path, luts, build_fast_luts(luts), None, 2304)

    def check(fn):
        head._draft_cache.clear()
        gc.collect()
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        start = time.perf_counter()
        data = fn()
        mx.synchronize()
        seconds = time.perf_counter() - start
        peak = mx.get_peak_memory() - base
        fields = {}
        for name, arr in zip(("codes", "scales", "biases", "order"), data[:4]):
            fields[name] = hashlib.sha256(np.asarray(arr).tobytes()).hexdigest()
        return dict(
            hashes=fields,
            rows=data[3].size,
            bits=data[4],
            extra_mlx_bytes=peak,
            setup_s=seconds,
        )

    results = {}
    for name, file in [
        ("default", "mtp_4bit.safetensors"),
        ("specialist", "mtp_4bit_8p9gb_v2.safetensors"),
    ]:
        with safe_open(LOCAL / "drafter" / file, framework="numpy") as f:
            ids = f.get_tensor("shortlist_ids") if "shortlist_ids" in f.keys() else None
        ref = check(lambda: head._ensure_draft_head(shortlist_ids=ids))
        candidate = check(lambda: build(head, ids))
        if any(ref[k] != candidate[k] for k in ("hashes", "rows", "bits")):
            raise RuntimeError(f"proposal head mismatch: {name}")
        results[name] = dict(upstream=ref, tiled=candidate)
    return dict(machine=host.identity(), tile_rows=ROWS, results=results)
