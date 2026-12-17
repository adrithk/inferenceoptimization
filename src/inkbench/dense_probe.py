"""Compare exact M5 projection tiles with one-row and pair-split calls."""

import json
import random
import statistics

import numpy as np

from . import LOCAL, dense, host, invariant
from .engine import check_assets
from .exact import revision
from .matvec_probe import timing
from .results import condition

WIDTHS = range(3, 33)
TIMED = (3, 4, 8, 16, 32)


def stages(mx, index):
    """Construct only the two attention stages. Leave all expert arrays unevaluated."""
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling.model import _ATTN_PROJECTIONS
    from runtime_mlx.inkling.split import (
        embedded_lut_format,
        load_layer_luts,
        load_luts,
    )

    path = LOCAL / "weights"
    stem = f"layer_{index:02d}"
    data = json.loads((path / f"{stem}_meta.json").read_text())["linears"]
    arrays = {
        key: np.asarray(value)
        for key, value in mx.load(str(path / f"{stem}_packed.safetensors")).items()
        if key.startswith("lin_") or embedded_lut_format(key) is not None
    }
    luts = load_luts(path)
    luts.update(load_layer_luts(path, index, arrays))
    fast = fk.build_fast_luts(luts)

    def item(name):
        spec = data[name]
        prefix = "lin_" + spec["safe"] + "_"
        return {
            "m": spec["m"],
            "fmt": spec["fmt"],
            **{
                k: arrays[prefix + k]
                for k in ("codes", "scales", "signs_in", "levels")
                if prefix + k in arrays
            },
        }

    qkv = [item(key) for attr, key in _ATTN_PROJECTIONS.items() if attr != "o_lin"]
    return {
        "qkv": fk.DenseStage(qkv, 2304, fast),
        "out": fk.DenseStage([item(_ATTN_PROJECTIONS["o_lin"])], 3072, fast),
    }


def check(mx, stage, reps, batch, rng):
    x = mx.random.normal((stage.n_mats, max(WIDTHS), stage.n)).astype(mx.float16)
    rows = mx.concatenate(
        [
            stage.matmul_rotated_f16(mx.contiguous(x[:, i : i + 1]), 1)
            for i in range(max(WIDTHS))
        ]
    )
    if not mx.all(mx.isfinite(rows)).item():
        raise RuntimeError("nonfinite reference")
    times = {}
    for width in WIDTHS:
        inputs = mx.contiguous(x[:, :width])
        args = (stage, inputs, width)
        ref = rows[:width]
        pair = (invariant.dense_rows, dense.project)
        for f in pair:
            if not invariant.same_bits(mx, ref, f(*args)):
                raise RuntimeError(
                    f"{f.__name__} failed for {stage.fids} at width {width}"
                )
        if reps and width in TIMED:
            times[str(width)] = timing(
                mx, pair, args, reps, batch, rng, labels=("pairs", "tile")
            )
    return dict(
        formats=stage.fids,
        equal=True,
        elements=sum(WIDTHS) * stage.total_out,
        timings=times,
    )


def summarize(cases):
    summary = {}
    for width in TIMED:
        medians = [row["timings"][str(width)]["median_us"] for row in cases]
        ratios = [m["pairs"] / m["tile"] for m in medians]
        summary[str(width)] = dict(
            stages=len(medians),
            faster=sum(r > 1 for r in ratios),
            min_ratio=min(ratios),
            median_ratio=statistics.median(ratios),
            max_ratio=max(ratios),
        )
    return summary


def measure(reps=9, batch=5):
    import mlx.core as mx

    check_assets()
    if reps < 0 or batch < 1:
        raise ValueError("invalid repetition count")
    mx.set_cache_limit(64 * 1024**2)
    mx.random.seed(1714)
    rng = random.Random(1714)
    before = host.sample()
    cases, skipped = [], []
    for index in range(24):
        if host.thermal() in ("serious", "critical"):
            raise RuntimeError("thermal stop")
        for kind, stage in stages(mx, index).items():
            if not dense.eligible(stage):
                skipped.append(dict(layer=index, kind=kind))
                continue
            cases.append(
                dict(layer=index, kind=kind, **check(mx, stage, reps, batch, rng))
            )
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
        widths=list(WIDTHS),
        skipped=skipped,
        summary=summarize(cases) if reps else {},
        cases=cases,
    )


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, allow_nan=False))
