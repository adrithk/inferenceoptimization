# Context limits, sustained runs and batch-invariant kernels

December 16, 2026 · 8-core M5 · 16 GB · AC power · serial decoder without a drafter · 32-token prefill chunks

This page covers the Phase 1 context ladder and the tools added for the sustained soak, the multi-prompt parity check, correction costs and batch-invariant kernels. Sections marked "not yet run" describe code that is implemented and unit tested but has no model results yet.

## How far can the exact baseline go without paging?

**Contexts up to 8,192 tokens fit with no model paging or swap growth. At 16,384 all three attempts paged the model process.** Only 512 and 2,048 passed the strict timing gate. Decode speed held near 21–22 tokens/s through 4,096, then fell to 17.1 at 8,192 and 14.3 at 16,384. Prompt processing slowed from 98 to 74 tokens/s, so the first token at 16,384 took 3.7 minutes.

| Context | Attempts | Strict-clean | Fit | Time to first token | Decode tok/s, all attempts | Peak MLX memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 1 | 1 | 5.2 s | 22.15 | 9,228 MB |
| 1,024 | 3 | 0 | 3 | 10.5 s | 21.63 | 9,398 MB |
| 2,048 | 3 | 1 | 3 | 21.0 s | 21.47 | 9,552 MB |
| 4,096 | 3 | 0 | 3 | 43.3 s | 20.46 | 9,663 MB |
| 8,192 | 3 | 0 | 3 | 100.0 s | 17.08 | 9,848 MB |
| 16,384 | 3 | 0 | 0 | 220.2 s | 14.29 | 10,295 MB |

[Public export](../evidence/m5/ladder.json). Each attempt used the first development coding prompt padded with the deterministic archive log, 64 generated tokens and a 10-second idle sample beforehand. Every repeated attempt reproduced the same output hash. The third 4,096 attempt decoded at 19.24 tok/s against 21.1 for the first two, so the pooled rate in the table is lower than either typical attempt. At 16,384 the three attempts recorded 68, 52 and 1 process page-ins, and the first also grew swap by 68 MB with 69,879 swapouts. The global attention cache grows by doubling, so its allocation reaches 512 MiB at this length. Peak MLX memory was 10.3 GB.

For held-out benchmarks this means 512, 2,048 and 4,096 fit, but clean timings at those lengths will need a quieter machine or more attempts. Lengths above 4,096 cost a substantial share of decode speed even for serial decoding.

**Why a new stop rule?** The [first ladder](../evidence/m5/ladder-strict.json) stopped at 512. All three attempts recorded system pageouts. None had process page-ins, disk reads or swap growth. The idle intervals between attempts, with the model loaded but no inference running, recorded 25 and 9 pageouts in 10 seconds. These pageouts come from memory pressure across the machine, which ran the Claude and ChatGPT desktop apps, several Claude Code processes and Wispr Flow. With a 9.2 GB model process on a 16 GB machine, other applications get paged even while the model is idle.

The ladder now classifies each attempt:

- **model**: this process read pages back or read from disk
- **growth**: system swap grew, or more than 16,384 swapouts occurred
- **background**: system pageouts or swapins only
- **clean**: no flag at all, the existing timing gate

It retries each length up to three times until one attempt is clean. It stops after a length where every attempt was classified as model or growth. The export reports two limits: the largest length reached with a clean attempt at every step, and the largest length that fit. **The benchmark gate is unchanged.** A background-only attempt still cannot contribute a timing.

Quitting other large applications before timing runs should raise the clean fraction. This has not been tested.

```sh
./inkling limits --drafter none --mode serial --context 512 1024 2048 4096 8192 16384 --tokens 64 --attempts 3 --idle-seconds 10 --out runs/ladder.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.limits ladder runs/ladder.jsonl
```

## Sustained throughput (not yet run)

`./inkling soak` now records every request instead of stopping at the first flagged timing. It loads one model, builds a serial reference, idles for ten minutes, waits for nominal thermals and then repeats the 256-token terminal question for 20 minutes. It stops only on a token mismatch, critical thermals or two consecutive requests with more than 16,384 swapouts. The export groups requests into five-minute windows. It reports pooled decode rates for all requests and for clean ones, the ratio of the last to the first window, the first non-nominal thermal reading and the fraction of time spent in inference.

The native prompt length matches the 20.88 tok/s serial baseline. That makes this the planned test of the provisional 26.1 tok/s target.

```sh
./inkling soak --drafter none --mode serial --context 0 --out runs/soak-serial.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.limits soak runs/soak-serial.jsonl
```

## Parity on the development prompts (not yet run)

`./inkling parity --suite dev` repeats the full-stream score check on the code, reasoning and prose development prompts at native length with a 256-token cap. It builds each serial reference and its score fingerprints in the same process, so no routing capture is needed. For linear 4 and upstream it runs five streams per prompt: native, the six projection controls, those plus one-row attention, the same seven with batch-invariant experts, and every projection batch-invariant with one-row message gates and attention. The file contains hashes and counts only.

```sh
./inkling parity --suite dev --out runs/parity-dev.jsonl
```

## What each correction costs (not yet run)

`./inkling overhead` times decoding with each correction enabled alone, then with the combined sets. It enters the corrections after prefill, exactly as the parity streams do, but reads back and hashes nothing. The report compares the time per verification round with the native decoder on the same prompt and mode, and the decode rate with interleaved serial runs. These Python-level splits bound what a dedicated kernel must recover. They are not a production path.

```sh
./inkling overhead --out runs/overhead.jsonl
./inkling overhead --input runs/overhead.jsonl
```

## Batch-invariant kernels

Reading the pinned runtime shows why verification arithmetic differs from serial decoding on this M5:

| Operation | One token | Block of 2–8 tokens |
| --- | --- | --- |
| Expert gate/up and down | Periodic per-slot kernel, slots on the grid's second axis, 16 lanes | Grouped kernel, up to four routes per expert, different reduction |
| SwiGLU and rotation | Evolved kernel in a three-part configuration | One-part configuration |
| Attention and output projections | Evolved `dot` kernel, 16 lanes, one FMA chain per token and row | An older dense kernel |
| Vocabulary head | Evolved `dot` kernel, 8 lanes, four rows per thread | Transposed 8×8 SIMD-group kernel |

The new [invariant module](../src/inkbench/invariant.py) runs each block through the single-token configuration in **one dispatch per kernel**. For experts it launches the single-token kernel over all 8·T slots, so each slot executes the same code it would execute alone. For dense projections and the head it widens the evolved `dot` kernel to T accumulators while keeping its lanes, rows per thread and reduction. The router uses batched matrix-vector products. Message gates and attention still run one row at a time.

### Expert projections: exact, but no cheaper

**The one-dispatch expert path matched one-row calls bit for bit in all 40 cases. The native grouped kernel differed in all 40.** Each case runs gate/up, the trellis output rotation, SwiGLU and down on a real packed layer (0, 6, 11 and 23) with synthetic FP16 activations. Widths were 2, 3, 4, 6 and 8 tokens, with either distinct experts per token or four of eight shared with the previous token. Layers 6 and 11 include NVFP4 down projections. All 32 expert sides in these layers use the periodic per-slot kernel for a single token, not the evolved kernel. [Raw results](../evidence/m5/invariant.json).

| Layer 6, median ms | Distinct experts · native | One row at a time | One dispatch | Four shared · native | One row at a time | One dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 tokens | 0.958 | 1.044 | 1.011 | 0.778 | 1.047 | 1.013 |
| 4 tokens | 1.974 | 2.031 | 1.965 | 1.195 | 2.017 | 1.947 |
| 8 tokens | 2.993 | 4.025 | 3.936 | 2.128 | 3.912 | 3.825 |

Each timing queues eight calls and divides the synchronized MLX evaluation time by eight, so most host dispatch cost overlaps the GPU. On the GPU the one-dispatch path costs about 0.5 ms per token per layer, the same as separate one-row calls. Each slot still reads its own expert's weights. The native grouped kernel decodes an expert once for up to four routes. That saves about 40% when tokens share half their experts and little when they share none.

**This bounds the strategy.** A batch-invariant expert kernel that keeps the per-slot arithmetic but shares weight decoding across routes to the same expert could at best approach native grouped cost. In the earlier 256-token replay, native linear 4 already ran at serial speed (22.4 tok/s) because acceptance fell. Exactness alone therefore cannot produce the 25% target on long responses. The gain must come from rounds that advance several tokens, from weight sharing across routes and from a cheaper verifier.

The planned next kernel keeps `_make_periodic_moe_t1_kernel`'s per-slot reduction and loads each weight chunk once for all slots routed to that expert.

### Dense projections and the head: exact and cheap

**The invariant dense path matched one-token calls in all 35 cases**: QKV and output projections in layers 0, 6 and 23 plus the vocabulary head, at widths 2–8. [Raw results](../evidence/m5/invariant-dense.json). Two kinds of stage exist in this model:

- **Lookup-table stages** (QKV in most layers and the head) use `_make_dense_stage_kernel` for one token. Compiling it for T tokens with the single-token geometry (two rows per thread, eight SIMD groups) was exact and faster than every alternative. The head at 8 tokens took **5.49 ms, against 5.76 ms native and 26.8 ms one row at a time**. Here the native `matmul_rotated_f16` was also already exact. The decoder's head instead uses the transposed 8×8 path for 2–8 tokens, which the earlier projection controls showed is not.
- **Evolved stages** (all output projections and QKV in layer 6) were exact with T accumulators, and fast at two tokens (layer 6 output: 0.057 ms vs 0.058 native). At six and eight tokens the widened kernel slowed sharply, to 0.49 ms against 0.10 native, consistent with register spilling. The code now splits such blocks into exact token pairs. That variant has not been timed yet.

Unlike the experts, dense weights are shared by every token, so a single-token kernel widened to the block keeps most of the batching benefit.

```sh
./inkling invariant > runs/invariant.json
```
