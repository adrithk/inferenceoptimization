"""GPU streaming copy with a data-dependent reduction check, no model required."""

import statistics
import time
from importlib.metadata import version


def measure():
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("Metal device not available")
    mx.set_default_device(mx.gpu)
    copy = mx.fast.metal_kernel(
        name="inkbench_copy",
        input_names=["src"],
        output_names=["dst"],
        source="uint i = thread_position_in_grid.x; ((device float4*) dst)[i] = ((const device float4*) src)[i];",
    )

    def run(a, n):
        return copy(
            inputs=[a],
            grid=(n // 4, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[mx.float32],
        )[0]

    results = []
    for size in (32, 128, 256):
        n = size * 2**18
        a = mx.arange(n, dtype=mx.float32)
        mx.eval(a)
        for _ in range(3):
            a = run(a, n)
            mx.eval(a)
        samples = []
        for _ in range(11):
            mx.synchronize()
            start = time.perf_counter()
            for _ in range(8):
                a = run(a, n)
                mx.eval(a)
            mx.synchronize()
            samples.append(8 * 2 * n * 4 / (time.perf_counter() - start) / 1e9)
        if not bool(mx.all(a == mx.arange(n, dtype=mx.float32))):
            raise RuntimeError("Copy mismatch")
        results.append(
            dict(mib=size, median_GBs=statistics.median(samples), samples=samples)
        )
        del a
        mx.clear_cache()
    return dict(
        mlx=version("mlx"),
        device=mx.device_info(),
        measurement="copy logical read + write GB/s",
        results=results,
    )


if __name__ == "__main__":
    import json

    print(json.dumps(measure(), indent=2, default=str))
