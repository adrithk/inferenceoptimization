"""Compare grouped Metal dispatches on the actual packed Inkling projections."""

import hashlib
import inspect
import random
import statistics
import textwrap
import time
from pathlib import Path

from . import LOCAL, host
from .engine import check_assets

SHA = "ef1c5ecc837ad9f624e6afabb48127c55146a2839ed198809f44b76c4dcd131b"
DEFAULT = (8, 4)
TILES = (DEFAULT, (4, 4), (8, 2), (4, 2))


def dispatch(sg, rps):
    """Specialize only threadgroup geometry. Keep 8 lanes per reduction."""
    from runtime_mlx.inkling import fast_kernels as fk

    if (sg, rps) not in TILES:
        raise ValueError("unsupported tile")
    if hashlib.sha256(Path(fk.__file__).read_bytes()).hexdigest() != SHA:
        raise RuntimeError("revalidate packed kernel against upstream")
    if fk._is_m4():
        raise ValueError("dispatch experiment requires M5 geometry")
    original = fk.UnifiedMoESide.__call__
    if (sg, rps) == DEFAULT:
        return original
    src = textwrap.dedent(inspect.getsource(original))
    old = "sg_g, rps_g, ntg_g, lpr_g = 8, 4, 160, 8"
    if src.count(old) != 1:
        raise RuntimeError("missing M5 dispatch")
    src = src.replace(old, f"sg_g, rps_g, ntg_g, lpr_g = {sg}, {rps}, 160, 8")
    ns = vars(fk).copy()
    exec(compile(src, "<inkbench.grouped>", "exec"), ns)
    return ns["__call__"]


def layer(index):
    import mlx.core as mx
    from runtime_mlx.inkling.fast_kernels import build_fast_luts
    from runtime_mlx.inkling.model import Inkling2Config, PackedMoE
    from runtime_mlx.inkling.split import load_layer_luts, load_luts, load_packed_arrays

    path = LOCAL / "weights"
    cfg = Inkling2Config.from_json(path / "config.json")
    arrays = load_packed_arrays(path, f"layer_{index:02}_packed")
    luts = load_luts(path)
    luts.update(load_layer_luts(path, index, arrays))
    return PackedMoE(
        arrays,
        luts,
        build_fast_luts(luts),
        mx.zeros((128, cfg.hidden_size)),
        mx.zeros((128,)),
        cfg,
    )


def patterns():
    rng = random.Random(1234)
    experts = rng.sample(range(128), 128)
    for t in (3, 4, 8):
        yield f"scatter{t}", [e for _ in range(t) for e in rng.sample(experts, 8)]
    for count in (4, 3, 5):
        yield (
            f"split{count}-{8 - count}",
            experts[:8] * count + experts[8:16] * (8 - count),
        )


def bench_side(side, ids, div, calls, reps, batch, rng):
    import mlx.core as mx
    from runtime_mlx.inkling.fast_kernels import _make_moe_plan_only_kernel, _u32

    slots = len(ids)
    x = mx.random.normal((slots // div, side.n_cols)).astype(mx.float16)
    eids = mx.array(ids, mx.uint32)
    plan = _make_moe_plan_only_kernel(side.fids, plan_cap=256, n_experts=128)(
        inputs=[eids, side.exp_fid, _u32(slots)],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(513,)],
        output_dtypes=[mx.uint32],
    )[0]
    mx.eval(x, plan)

    def run(fn):
        return fn(side, x, eids, x_div=div, plan=plan, x_raw_f16=x)

    ref = side(x, eids, x_div=div, x_raw_f16=x)
    if not mx.all(mx.isfinite(ref)).item():
        raise RuntimeError("non-finite reference projection")
    for name, fn in calls.items():
        y = run(fn)
        if not mx.array_equal(mx.view(ref, mx.uint32), mx.view(y, mx.uint32)).item():
            raise RuntimeError(f"{name} changed projection bits")
    ms = {k: [] for k in calls}
    order = list(calls)
    for _ in range(reps):
        rng.shuffle(order)
        for k in order:
            outputs = [run(calls[k]) for _ in range(batch)]
            mx.synchronize()
            start = time.perf_counter_ns()
            mx.eval(*outputs)
            mx.synchronize()
            ms[k].append((time.perf_counter_ns() - start) / (1e6 * batch))
    return dict(
        slots=slots,
        unique=len(set(ids)),
        bitwise_equal=True,
        median_ms={k: statistics.median(v) for k, v in ms.items()},
        samples_ms=ms,
    )


def measure(reps=21, batch=8, index=0):
    check_assets()
    import mlx.core as mx

    machine = host.identity()
    if machine["chip"] != "Apple M5":
        raise ValueError("this sweep targets the base M5")
    if reps < 1 or batch < 1:
        raise ValueError("empty sweep")
    mx.random.seed(23)
    rng = random.Random(931)
    calls = {f"{s}x{r}": dispatch(s, r) for s, r in TILES}
    m = layer(index)
    sides = [("gate_up", m.gu_unified, 8), ("down", m.dn_unified, 1)]
    # Compile both projection families and populate the pool before VM sampling.
    for _, side, div in sides:
        bench_side(side, dict(patterns())["scatter8"], div, calls, 1, batch, rng)
    start = host.sample()
    results = {}
    for key, side, div in sides:
        results[key] = {
            name: bench_side(side, ids, div, calls, reps, batch, rng)
            for name, ids in patterns()
        }
    end = host.sample()
    return dict(
        machine=machine,
        layer=index,
        reps=reps,
        batch=batch,
        baseline="8x4",
        description="SIMD groups x rows per group. Synthetic routes and inputs. Precomputed plan. Timed MLX evaluation of queued projections.",
        thermal=[start["thermal"], end["thermal"]],
        issues=host.issues(start, end),
        results=results,
    )
