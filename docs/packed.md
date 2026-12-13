# Why the fifth route matters

How much does it cost to verify eight tokens at once? Each token routes to eight experts. For a controlled comparison, use the same 16 experts and the same total of 64 assignments in every case. With four assignments per expert, the grouped kernel can finish in 16 work units. Giving eight experts three assignments each and eight experts five each takes 24 units. The second group now needs two units per expert.

[Raw measurements](../evidence/packed.json) use layer 0 of the pinned 8.9 GB model with synthetic activations and routes. The 5/3 case swaps the two sets of experts to check sensitivity to which packed formats get more work.

| Assignments per expert | Work units | Gate/up median | Down median |
| --- | ---: | ---: | ---: |
| 4 and 4 | 16 | 0.736 ms | 0.389 ms |
| 3 and 5 | 24 | 1.041 ms | 0.545 ms |
| 5 and 3 | 24 | 1.046 ms | 0.548 ms |

These are the upstream 8×4 dispatch results. In the 3/5 case, median gate/up time rose 41% and down time rose 40%. Counting distinct experts alone misses this difference. The experiment cannot say how often this happens during generation. A scheduler would have to estimate the marginal work before it has the actual target routes.

## Reproduce

After setup, run the following from the root on a base M5.

```sh
./inkling packed --reps 21 > runs/packed.json
```

[The probe](../src/inkbench/packed.py) loads one layer, builds real mixed-format projection buffers and precomputes a route plan. It varies SIMD groups per threadgroup (8 or 4) and the rows parameter (4 or 2) in upstream’s Metal generator. All four configurations retain the same eight-lane reduction. Every tested output matched the upstream FP32 bits. The three alternatives improved the best median by less than 1% relative to upstream in each case. We kept the upstream dispatch.

The harness prepares eight calls for each sample, synchronizes, times MLX evaluation through completion, and divides by eight. It randomizes configuration order within each repetition. Repeated inputs can benefit from cache reuse. The measured section began and ended in nominal thermal state with no VM flags. These are projection measurements only. They exclude routing, attention, sampling and the rest of the decoder.
