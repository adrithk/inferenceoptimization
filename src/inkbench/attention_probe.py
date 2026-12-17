"""Synthetic attention cases for serial-order Metal kernels. No model weights needed."""

import json
import os
import random
import statistics
import time

from . import attention, host
from .exact import Verification, causal_paths, revision
from .invariant import same_bits
from .results import condition

# Length of previously stored history, first stored position, sliding, width, shape.
CASES = [
    (0, 0, False, 4, "tree"),
    (41, 0, False, 2, "chain"),
    (61, 0, True, 8, "tree"),
    (128, 0, False, 4, "chain"),
    (128, 0, False, 8, "chain"),
    (128, 0, False, 8, "tree"),
    (128, 0, False, 16, "tree"),
    (128, 0, False, 32, "chain"),
    (246, 0, False, 8, "tree"),
    (252, 0, False, 8, "tree"),
    (255, 0, False, 4, "chain"),
    (512, 0, False, 4, "chain"),
    (512, 0, False, 8, "tree"),
    (1024, 256, True, 8, "tree"),
    (1162, 1792, True, 4, "chain"),
    (1280, 3072, True, 16, "tree"),
    (2045, 0, False, 4, "chain"),
    (2048, 0, False, 8, "tree"),
    (4096, 0, False, 4, "chain"),
    (4096, 0, False, 8, "tree"),
    (8192, 0, False, 8, "tree"),
]


def layout(width, shape):
    if shape == "chain":
        return causal_paths(width, None)
    if shape != "tree":
        raise ValueError("unknown shape")
    parents = [-1] + [(i - 1) // 2 for i in range(1, width)]
    paths = [[0]]
    for i, p in enumerate(parents[1:], 1):
        paths.append([*paths[p], i])
    return causal_paths(width, dict(parents=parents, paths=paths))


def case(mx, history, start, sliding, width, shape, reps, batch, rng):
    from runtime_mlx.inkling import fast_kernels as fk

    paths = layout(width, shape)
    index = attention.ancestry(paths)
    table = None if index is None else mx.array(index, dtype=mx.uint32)
    # Exercise spare capacity and ensure accidentally reading a sibling, old
    # prefix or padded key is visible in the output.
    length = history + width
    capacity = length + 23
    q = mx.random.normal((width, 24, 128))
    kv = mx.random.normal((2, 8, capacity, 128)).astype(mx.float16)
    rel = mx.random.normal((width, 24, 16))
    projection = mx.random.normal((1024, 16)).astype(mx.float16) * 0.1
    inputs = mx.random.normal((width, 2304))
    sinks = mx.random.normal((24, 2304)).astype(mx.float16) * 0.02
    args = (
        q,
        kv,
        rel,
        projection,
        inputs,
        sinks,
        width,
        length,
        start,
        start + history,
        capacity,
        sliding,
    )
    mx.eval(q, kv, rel, projection, inputs, sinks)
    v = object.__new__(Verification)
    v.mx, v.attention, v.paths, v.table = (
        mx,
        fk.gqa_relpos_sinks_sdpa_fast,
        paths,
        table,
    )

    def run(parallel):
        v.parallel = parallel
        return v.attend(*args)

    ref, out = run(False), run(True)
    mx.eval(ref, out)
    if not mx.all(mx.isfinite(ref)).item() or not same_bits(mx, ref, out):
        bad = int(mx.sum(mx.view(ref, mx.uint32) != mx.view(out, mx.uint32)).item())
        raise RuntimeError(
            f"{bad} unequal or nonfinite values at {(history, start, sliding, width, shape)}"
        )
    fallback = attention.partitions(history + 1, sliding) != attention.partitions(
        length, sliding
    )
    copies = sum(p is not None for p in paths)
    row = dict(
        history=history,
        start=start,
        sliding=sliding,
        width=width,
        shape=shape,
        equal=True,
        elements=width * 3072,
        fallback=fallback,
        prefix_copy_bytes_avoided=0 if fallback else copies * history * 2 * 8 * 128 * 2,
    )
    if reps and not fallback:
        timing = {"rows": [], "grid": []}
        order = list(timing)
        for _ in range(reps):
            rng.shuffle(order)
            for name in order:
                outputs = [run(name == "grid") for _ in range(batch)]
                mx.synchronize()
                t = time.perf_counter_ns()
                mx.eval(*outputs)
                mx.synchronize()
                timing[name].append((time.perf_counter_ns() - t) / batch / 1000)
        row.update(
            median_us={k: statistics.median(a) for k, a in timing.items()},
            samples_us=timing,
        )
    return row


def measure(reps=11, batch=6):
    import mlx.core as mx

    if os.getenv("LAMQ_FUSED_SDPA", "1").strip() != "1" or reps < 0 or batch < 1:
        raise ValueError("use default attention and nonnegative repetitions")
    mx.set_cache_limit(64 * 1024**2)
    mx.random.seed(1712)
    rng = random.Random(1712)
    before = host.sample()
    cases = []
    for c in CASES:
        if host.thermal() in ("serious", "critical"):
            raise RuntimeError("thermal stop")
        cases.append(case(mx, *c, reps, batch, rng))
    after = host.sample()
    return dict(
        machine=host.identity(),
        verifier_revision=revision(),
        diagnostic=True,
        reps=reps,
        batch=batch,
        **condition(
            dict(before=before, after=after, issues=host.issues(before, after))
        ),
        cases=cases,
    )


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
