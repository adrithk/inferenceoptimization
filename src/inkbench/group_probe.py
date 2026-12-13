"""Synthetic packed weight-sharing probe. No dependency on model downloads.
One SIMD group computes a single output row for up to W routed activations.
This tests the 4/5 boundary, not the full upstream dequantizer or model.
"""

import json
import random
import statistics
import time
from importlib.metadata import version


def make(mx, width, vector=False):
    # Same lane-to-column mapping at every width to preserve reduction order.
    source = """
    constexpr uint K=2304, R=2304, W=WIDTH;
    uint i=thread_position_in_grid.x;
    uint row=(i>>5)%R, lane=i&31u, unit=i/(32*R);
    uint expert=plan[2*unit], start=plan[2*unit+1];
    uint count=min(W, uint(routes[expert])-start);
    float acc[W]={0};
    for(uint b=lane; b<K/8; b+=32) {
        uint w=codes[(expert*R+row)*(K/8)+b];
        float s=float(scales[(expert*R+row)*(K/16)+(b>>1)]);
        for(uint k=0;k<8;++k) {
            float weight=(float((w>>(4*k))&15)-8.f)*s;
            for(uint j=0;j<count;++j)
                acc[j]=fma(weight,float(X[((expert*16+start+j)*K)+8*b+k]),acc[j]);
        }
    }
    for(uint j=0;j<count;++j){
        float sum=simd_sum(acc[j]);
        if(lane==0) Y[(base[expert]+start+j)*R+row]=sum;
    }
    """.replace("WIDTH", str(width))
    if vector:
        # Hoist packed weights, vectorize inputs and unroll the route dimension.
        source = (
            source[: source.index("        for(uint k=0;")]
            + """
        float4 lo=(float4(uint4(w)>>uint4(0,4,8,12)&uint4(15u))-8.f)*s;
        float4 hi=(float4(uint4(w)>>uint4(16,20,24,28)&uint4(15u))-8.f)*s;
        #pragma clang loop unroll(full)
        for(uint j=0;j<W;++j) {
            if(j<count){
                uint idx=((expert*16+start+j)*K)/4+2*b;
                const device half4* input=(const device half4*) X;
                float4 a=float4(input[idx]), h=float4(input[idx+1]);
                #pragma clang loop unroll(full)
                for(uint k=0;k<4;++k) acc[j]=fma(lo[k],a[k],acc[j]);
                #pragma clang loop unroll(full)
                for(uint k=0;k<4;++k) acc[j]=fma(hi[k],h[k],acc[j]);
            }
        }
    }
    """
            + source[source.index("    for(uint j=0;j<count;++j){") :]
        )
    return mx.fast.metal_kernel(
        name=f"group_probe_w{width}_v{int(vector)}",
        input_names=["codes", "scales", "X", "routes", "base", "plan"],
        output_names=["Y"],
        source=source,
    )


def measure(style="vector"):
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    n = 2304
    experts = 16
    mx.random.seed(25)
    codes = mx.random.randint(0, 2147483647, (experts, n, n // 8), dtype=mx.uint32)
    scales = mx.random.uniform(
        low=0.01, high=0.1, shape=(experts, n, n // 16), dtype=mx.float16
    )
    x = mx.random.normal((experts, 16, n), dtype=mx.float16)
    mx.eval(codes, scales, x)
    kernels = {
        w: make(mx, w, style == "vector" or (style == "mixed" and w != 1))
        for w in (1, 4, 8)
    }
    results = []
    rng = random.Random(117)
    for pattern in ((4, 4), (3, 5), (2, 6), (1, 7), (8, 8), (7, 9)):
        counts = list(pattern) * (experts // 2)
        total = sum(counts)
        buffers = {}
        for w in kernels:
            plan = [
                z
                for e, c in enumerate(counts)
                for start in range(0, c, w)
                for z in (e, start)
            ]
            inputs = [codes, scales, x] + [
                mx.array(a, dtype=mx.uint32)
                for a in (counts, [sum(counts[:i]) for i in range(experts)], plan)
            ]
            mx.eval(*inputs)
            buffers[w] = (len(plan) // 2, inputs)

        def run(w):
            units, inputs = buffers[w]
            return kernels[w](
                inputs=inputs,
                grid=(units * n * 32, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(total, n)],
                output_dtypes=[mx.float32],
            )[0]

        ref = run(1)
        mx.eval(ref)
        if not bool(mx.all(mx.isfinite(ref))) or not bool(mx.any(ref != 0)):
            raise RuntimeError("degenerate reference")
        for w in kernels:
            if not bool(mx.all(mx.view(run(w), mx.uint32) == mx.view(ref, mx.uint32))):
                raise RuntimeError("divergent kernel")
        orders = list(kernels)
        ms = {w: [] for w in kernels}
        for rep in range(24):
            rng.shuffle(orders)
            for w in orders:
                mx.synchronize()
                start = time.perf_counter()
                for _ in range(4):
                    mx.eval(run(w))
                mx.synchronize()
                if rep >= 3:
                    ms[w].append((time.perf_counter() - start) * 250)
        median = {w: statistics.median(values) for w, values in ms.items()}
        results.append(
            dict(
                pattern=pattern,
                units={w: b[0] for w, b in buffers.items()},
                ms=ms,
                median_ms=median,
                speedup8over4=median[4] / median[8],
                bitwise_equal=True,
            )
        )
    return dict(
        style=style,
        description="Synthetic affine 4-bit expert gate/up projection, 16 experts, 2304 x 2304, FP16 scales per 16 weights",
        mlx=version("mlx"),
        device=mx.device_info(),
        measurements=results,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--style", choices=("scalar", "mixed", "vector"), default="vector"
    )
    print(json.dumps(measure(parser.parse_args().style), indent=2, default=str))
