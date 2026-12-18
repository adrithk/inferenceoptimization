"""Metal command-buffer intervals. Loaded only in a separate diagnostic process."""

import ctypes as c
import statistics
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from . import LOCAL


def intervals(samples, elapsed):
    """Intersect with the observation window and count overlapping buffers once."""
    cursor = busy = 0.0
    gaps = []
    for _, start, end in sorted(samples, key=lambda row: row[1]):
        if end <= start:
            raise ValueError("invalid command buffer timestamp")
        start, end = max(start, 0), min(end, elapsed)
        if end <= start:
            continue
        if start > cursor:
            gaps.append(start - cursor)
        busy += max(0, end - max(start, cursor))
        cursor = max(cursor, end)
    if not busy:
        raise RuntimeError("No Metal activity captured. Check the MLX backend.")
    return dict(
        buffers=len(samples),
        gpu_span_s=busy,
        wall_s=elapsed,
        coverage=busy / elapsed,
        gap_max_ms=1000 * max([elapsed - cursor, *gaps]),
        median_buffer_ms=1000 * statistics.median(b - a for _, a, b in samples),
    )


class Timeline:
    def __init__(self):
        self.lib = c.CDLL(str(LOCAL / "timeline.dylib"))
        self.lib.install_timeline.restype = c.c_bool
        self.lib.start_timeline.restype = c.c_double
        self.lib.stop_timeline.argtypes = (c.c_void_p, c.c_int)
        if not self.lib.install_timeline():
            raise RuntimeError("Could not register Metal completion handlers")
        self.samples = ((c.c_double * 3) * 65536)()

    def start(self):
        self.origin = self.lib.start_timeline()
        self.t0 = time.perf_counter()

    def stop(self):
        elapsed = time.perf_counter() - self.t0
        n = self.lib.stop_timeline(self.samples, len(self.samples))
        if n < 0:
            raise RuntimeError(f"Metal timeline incomplete ({n})")
        data = [[v - self.origin for v in self.samples[i]] for i in range(n)]
        # Empty or synchronization-only submissions may have no usable duration.
        good = [r for r in data if r[2] > r[1] >= -0.01 and r[1] <= elapsed]
        summary = intervals(good, elapsed)
        summary.update(
            submissions=n,
            missing_duration=n - len(good),
            zero_duration=sum(x[2] == x[1] for x in data),
        )
        return good, summary


@contextmanager
def host_calls(mx):
    totals = Counter()
    counts = Counter()

    def wrap(name):
        original = getattr(mx, name)

        def timed(*args, **kwargs):
            t = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                totals[name] += time.perf_counter() - t
                counts[name] += 1

        return timed

    with ExitStack() as stack:
        for name in ("eval", "async_eval", "synchronize"):
            stack.enter_context(patch.object(mx, name, wrap(name)))
        yield dict(wall_s=totals, calls=counts)


def demo():
    import mlx.core as mx

    trace = Timeline()
    a = mx.ones((512, 512))
    mx.eval(a)
    mx.synchronize()
    trace.start()
    for _ in range(8):
        a = a @ a
        mx.eval(a)
    mx.synchronize()
    _, summary = trace.stop()
    print(summary)


if __name__ == "__main__":
    demo()


@contextmanager
def split_ops(mx, trace):
    """Force graph boundaries only in the attribution pass. No nested labels."""
    from . import attention, dense, invariant, m5_decode
    from runtime_mlx.inkling import model as m
    from runtime_mlx.inkling import fast_kernels as fk
    from runtime_mlx.inkling.drafter import DSparkDrafterMLX as Draft

    def arrays(x):
        if isinstance(x, mx.array):
            yield x
        elif isinstance(x, dict):
            yield from arrays(tuple(x.values()))
        elif isinstance(x, (list, tuple)):
            for value in x:
                yield from arrays(value)

    spans = []
    nested = False

    def wrap(fn, group):
        def split(*args, **kwargs):
            nonlocal nested
            if nested:
                return fn(*args, **kwargs)
            label = group
            if group == "experts":
                div = args[3] if len(args) > 3 else kwargs["x_div"]
                label = "gate_up" if div == 8 else "down"
            nested = True
            try:
                inputs = list(arrays((args, kwargs)))
                if inputs:
                    mx.eval(*inputs)
                mx.synchronize()
                start = time.perf_counter() - trace.t0
                result = fn(*args, **kwargs)
                outputs = list(arrays(result))
                if group == "draft_context":
                    outputs.extend(
                        arrays((args[0].f_rnn, args[0].ctx_k, args[0].ctx_v))
                    )
                if outputs:
                    mx.eval(*outputs)
                mx.synchronize()
                spans.append((start, time.perf_counter() - trace.t0, label))
                return result
            finally:
                nested = False

        return split

    targets = [
        (invariant, "grouped_side", "experts"),
        (invariant, "head_rows", "head"),
        (dense, "project", "attention_projection"),
        (invariant, "dense_rows", "attention_projection"),
        (invariant, "direct_swiglu", "activation"),
        (attention, "attention", "attention"),
        (m.PackedLMHead, "_ordered_logits", "head"),
        (fk.UnifiedMoESide, "__call__", "experts"),
        (fk.DenseStage, "matmul_rotated_f16", "attention_projection"),
        (fk.DenseStage, "matmul_rotated_sg8_f16", "attention_projection"),
        (m, "gqa_relpos_sinks_sdpa_fast", "attention"),
        (m, "sigmoid_top8_norm_and_plan_fast", "router_plan"),
        (m, "sigmoid_top8_norm_fast", "router_plan"),
        (m, "swiglu_rht_1152_fast", "activation"),
        (Draft, "propose_gpu", "draft"),
        (Draft, "propose_eagle2_forest_gpu", "draft"),
        (m5_decode, "propose_linear_probs", "draft"),
        (Draft, "push_context", "draft_context"),
    ]
    with ExitStack() as stack:
        for cls, name, group in targets:
            stack.enter_context(
                patch.object(cls, name, wrap(getattr(cls, name), group))
            )
        yield spans


def attribute(data, spans):
    """Use the CPU submit timestamp to map a completed buffer into a forced window."""
    by_group = Counter()
    index = 0
    for submitted, start, end in sorted(data):
        while index < len(spans) and spans[index][1] < submitted:
            index += 1
        group = "other"
        if index < len(spans) and spans[index][0] <= submitted:
            group = spans[index][2]
        by_group[group] += (end - start) * 1000
    return dict(gpu_ms=by_group, op_calls=Counter(g for _, _, g in spans))
