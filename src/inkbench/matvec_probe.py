"""Check the exact batched matvec against one position at a time on pinned weights."""

import json
import random
import statistics
import time

from . import LOCAL, host
from .exact import matvec, message_gate, revision
from .results import condition

WIDTHS = range(2, 33)
TIMED = (2, 4, 8, 16, 32)
GATES = {
    "single": "_msg_1x_compiled",
    "shared": "_msg_3x_shared_h_compiled",
    "split": "_msg_3x_split_h_compiled",
}


def weights(mx, arrays, layer, kind):
    def tensor(key):
        return arrays[f"model.layers.{layer}.{key}.weight"]

    if kind == "router":
        return (tensor("mlp.gate").astype(mx.float16),)

    branches = ["mlp"] if kind == "single" else ["q", "k", "v"]

    def projection(name):
        w = [
            tensor(f"{g}_message_gate.{name}_proj").astype(mx.bfloat16)
            for g in branches
        ]
        return w[0] if len(w) == 1 else mx.stack(w)

    down = projection("down")
    dh, dm = down[..., :2304], down[..., 2304:]
    if len(branches) == 3:
        # PackedDecoderLayer stacks Q/K/V after splitting the hidden and message weights.
        dh, dm = mx.contiguous(dh), mx.contiguous(dm)
    return (
        dh,
        dm,
        mx.concatenate(
            [projection("forget_gate"), projection("message_gate")], axis=-2
        ),
    )


def activations(mx, kind, width):
    h = mx.random.normal((3, width, 2304) if kind == "split" else (width, 2304))
    if kind == "router":
        return (h.astype(mx.float16),)
    return h, mx.random.normal((width, 2304) if kind == "single" else (3, width, 2304))


def reference(mx, kind):
    from runtime_mlx.inkling import model

    if kind == "router":

        def router(h, weight):
            return mx.concatenate([h[i : i + 1] @ weight.T for i in range(h.shape[0])])

        return router

    gate = getattr(model, GATES[kind])

    def apply(h, messages, *w):
        return mx.concatenate(
            [
                gate(
                    mx.contiguous(h[..., i : i + 1, :]),
                    mx.contiguous(messages[..., i : i + 1, :]),
                    *w,
                )
                for i in range(h.shape[-2])
            ],
            axis=-2,
        )

    return apply


def compare(mx, functions, args):
    ref, out = [f(*args) for f in functions]
    if (
        ref.dtype != out.dtype
        or ref.shape != out.shape
        or not mx.all(mx.isfinite(ref)).item()
    ):
        raise ValueError("invalid shape, type or nonfinite reference")
    if not mx.array_equal(mx.view(ref, mx.uint16), mx.view(out, mx.uint16)).item():
        raise ValueError("bitwise mismatch")
    return ref.size


def timing(mx, pair, args, reps, batch, rng, labels=("rows", "batched")):
    # Include Python graph construction here. Removing the loop is part of the change.
    samples = {label: [] for label in labels}
    order = list(zip(samples, pair, strict=True))
    for _ in range(reps):
        rng.shuffle(order)
        for name, f in order:
            mx.synchronize()
            start = time.perf_counter_ns()
            outputs = [f(*args) for _ in range(batch)]
            mx.eval(*outputs)
            mx.synchronize()
            samples[name].append((time.perf_counter_ns() - start) / batch / 1e3)
            del outputs
    return dict(
        median_us={k: statistics.median(v) for k, v in samples.items()},
        samples_us=samples,
    )


def measure(reps=11, batch=8):
    import mlx.core as mx
    from .engine import check_assets

    check_assets()
    if reps < 0 or batch < 1:
        raise ValueError("invalid measurement dimensions")
    mx.set_cache_limit(64 * 1024**2)
    mx.random.seed(1713)
    rng = random.Random(1713)
    arrays = mx.load(str(LOCAL / "weights/steering.safetensors"))
    gate = message_gate(mx)
    before = host.sample()
    coverage, times = {}, []
    for kind in ("router", *GATES):
        pair = (reference(mx, kind), matvec if kind == "router" else gate)
        layers = range(24) if kind == "router" else range(6, 18)
        elements = 0
        for layer in layers:
            if host.thermal() in ("serious", "critical"):
                raise RuntimeError("thermal stop")
            w = weights(mx, arrays, layer, kind)
            for width in WIDTHS:
                args = (*activations(mx, kind, width), *w)
                mx.eval(*args)
                try:
                    elements += compare(mx, pair, args)
                except ValueError as e:
                    raise RuntimeError(f"{kind} layer {layer} width {width}") from e
                if reps and layer == 10 and width in TIMED:
                    times.append(
                        dict(
                            kind=kind,
                            width=width,
                            layer=layer,
                            **timing(mx, pair, args, reps, batch, rng),
                        )
                    )
        coverage[kind] = dict(layers=list(layers), equal=True, elements=elements)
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
        coverage=coverage,
        timings=times,
    )


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, allow_nan=False))
