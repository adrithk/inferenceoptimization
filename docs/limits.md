# Context limits, sustained runs and batch-invariant kernels

December 16–17, 2026 · 8-core M5 · 16 GB · 32-token prefill chunks

The ladder ran on AC power. The serial soak ran separately on battery and on AC, with no drafter. The parity and timing runs loaded the default drafter, and each section gives its power source.

This page covers the Phase 1 context ladder and the tools added for the sustained soak, the multi-prompt parity check, correction costs and batch-invariant kernels.

These measurements describe the first diagnostic implementations. The [integrated verifier](exact.md) now batches the router, message gates and attention while preserving serial scores in the development checks.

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

## Sustained throughput

`./inkling soak` records every request, including flagged timings. It loads one model, builds a serial reference, idles for ten minutes, waits for nominal thermals and then repeats the 256-token terminal question for a requested 20 minutes. A token mismatch, critical thermals or two consecutive requests with more than 16,384 swapouts stop the run. Use `--require-ac` to stop if AC power cannot be confirmed. The export groups requests into five-minute windows and reports `completed_window` separately from exactness and timing eligibility.

```sh
./inkling soak --require-ac --drafter none --mode serial --context 0 --out runs/soak-serial.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.limits soak runs/soak-serial.jsonl
```

The first serial soak ([evidence](../evidence/m5/soak.json)) ran on battery. It completed 50 requests in 759 seconds and stopped early under the swap rule, when two consecutive requests each recorded more than 16,384 swapouts. **All 50 requests reproduced the serial reference.** Requests ran back to back: prefill and decoding filled 99.6% of the elapsed time.

| Requests | Count | Pooled decode |
| --- | ---: | ---: |
| Nominal thermals (first 90 s) | 6 | 21.44 tok/s |
| "Fair" thermals, no swapouts | 36 | 17.66 tok/s |
| "Fair" thermals, no swapouts, after 300 s | 23 | 17.07 tok/s |
| "Fair" thermals with swapouts | 8 | 15.34 tok/s |
| All | 50 | 17.61 tok/s |

| Window | Requests | Pooled decode |
| --- | ---: | ---: |
| 0–300 s | 21 | 19.24 tok/s |
| 300–600 s | 20 | 16.58 tok/s |
| 600–759 s | 9 | 16.61 tok/s |

The last window ran at 0.86 of the first. The thermal state left "nominal" after 90 seconds and stayed "fair". Throughput also fell on requests with no swapouts, consistent with thermal slowdown. Requests with swapouts averaged about 2 tok/s less than the other warm requests. Only two requests passed the strict timing gate. System pageouts flagged 47 of 50 requests. Twenty-nine requests also read pages into the model process, which the ladder classifies as model paging. Apart from the first request, each of these read under 5 MB. The first request reread 4.7 GB from disk, because the model had been paged out during the ten-minute idle period. Its time to first token was 17 s. Afterward it ranged from 0.24 to 0.41 s, with a median of 0.31 s.

### Plugged-in serial soak

The [AC run](../evidence/m5/soak-ac.json) completed the 1,200-second window on December 17. All 84 responses matched the same 256-token reference as the battery run. **Every request recorded system pageouts.** These numbers describe performance with memory pressure. None qualifies as a clean baseline.

| Request start | Requests | Pooled decode |
| --- | ---: | ---: |
| 0–300 s | 23 | 20.44 tok/s |
| 300–600 s | 21 | 17.71 tok/s |
| 600–900 s | 20 | 17.47 tok/s |
| 900–1,200 s | 20 | 17.44 tok/s |
| Entire run | 84 | 18.25 tok/s |

The final request extended elapsed time to 1,213.46 seconds. Prefill and decoding occupied 99.63% of elapsed time. The first request with a non-nominal thermal reading started at 126.53 seconds. The last five-minute group ran 14.7% slower than the first. Thermal state and paging both varied, so their individual effects cannot be isolated from this run.

The first request after the ten-minute cooldown read 3.04 GB from disk and took 10.27 seconds to produce the first token. The other 83 requests took 0.24–0.33 seconds to do so. The pressure classifier counted 23 requests with reads by the model process, two with memory growth and 59 with background-only flags. The latter still fail the timing gate.

The earlier [20.88 tok/s result](results.md#how-stable-is-the-exact-serial-baseline) measures three warm requests on a cool machine. The sustained goal remains a relative 25% gain over the strongest eligible baseline under matched conditions. Comparing a cool candidate with a throttled baseline would overstate the improvement.

## Parity on the development prompts

**With one more control, every stream is exact: both decoders on all three prompts, every token and all 255 post-prefill score rows.** All seven one-row controls, and the one-dispatch kernels that replace them, fixed five of six streams. The sixth, upstream on the reasoning prompt, differed from score row 25 and token 161 under each of those sets. It was the only stream that verified 16- and 32-wide blocks. The cause was the QKV input rotation. A block rotates its rows with five sign sets in one call, 5·T output rows, and `rht_in_2304_fast` switches to a 64-row SIMD-group kernel at 64 rows, which is T ≥ 13. A single token produces five rows and always uses the per-row kernel. The `rotation` control (`invariant.rotate_rows`) splits such calls into chunks of at most twelve tokens and reassembles the sign-major layout. With it, that stream is [exact too](../evidence/m5/parity-dev-rotated.jsonl).

The [suite](../evidence/m5/parity-dev.jsonl) used the default drafter, the first development prompt in each domain at native length (39–61 tokens) and a 256-token cap. The first two runs used AC power. The grouped and rotation runs used battery. Cells give the first differing token, or ✓ when all 256 matched, then unequal score rows over rows compared.

| Prompt · decoder | Native | Six projection controls | Plus one-row attention | Plus one-dispatch experts | One-dispatch dense, experts and head | Same, grouped experts | Plus chunked QKV rotation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code · linear 4 | 84 · 84/84 | ✓ · 41/255 | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** |
| Code · upstream | 131 · 131/131 | 144 · 88/144 | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** |
| Reasoning · linear 4 | 93 · 93/93 | ✓ · 61/255 | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** |
| Reasoning · upstream | ✓ · 255/255 | ✓ · 252/255 | 161 · 137/161 | 161 · 137/161 | 161 · 137/161 | 161 · 137/161 | ✓ · **0/255** |
| Prose · linear 4 | 119 · 119/119 | ✓ · 39/255 | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** |
| Prose · upstream | 64 · 64/64 | 76 · 42/76 | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** | ✓ · **0/255** |

The last two columns keep one-row router products, message gates and attention. The [grouped-expert column](../evidence/m5/parity-dev-grouped.jsonl) replaces the per-slot expert kernel with the [row-exact grouped kernel](#expert-projections-exact-at-native-grouped-cost) and changed no result. A [focused rerun](../evidence/m5/parity-dev-invariant.jsonl) produced it after two errors were fixed. The first all-invariant run [failed on every stream](../evidence/m5/parity-dev.jsonl):

- MLX batched matrix-vector products for the router, `(T,1,K) @ W.T`, differ from one-row `(1,K) @ W.T` products at every tested width.
- The head's input rotation switches kernels once n_signs × T reaches 64. With eight sign blocks that happens at eight tokens. The head now rotates at most seven tokens per call.

Two observations:

- Upstream on the reasoning prompt kept every token natively while every score row differed. Equal tokens do not imply equal arithmetic.
- The upstream failure that the first sets missed was the only one with 16- and 32-wide blocks. It came from the QKV rotation's kernel switch at 64 output rows and is fixed by the chunked rotation. The one-row attention control has still only been checked on these short contiguous histories.

```sh
./inkling parity --suite dev --out runs/parity-dev.jsonl
./inkling parity --suite dev --grouped --out runs/parity-dev-grouped.jsonl
```

## What each correction costs

**In the first timing run, the fastest exact configuration, linear 4 with one-dispatch projections and one-row router products, message gates and attention, took 1.20 times as long per round as native linear 4. That made it about 17% slower than serial under the same conditions.** All seven one-row controls cost 1.63 times native. Expert projections were the largest single cost. The [row-exact grouped expert kernel](#with-the-row-exact-grouped-expert-kernel) later brought the exact set to 1.06.

The [timing run](../evidence/m5/overhead.json) loaded the default drafter and interleaved two serial requests with 30 speculative requests on each development prompt: native decoding and 14 correction sets for each decoder. It applied corrections after prefill, used 256-token caps and read nothing back. Each cell is one request per prompt. **The machine was paging heavily throughout.** Power switched from AC to battery after 67 of the 96 requests. All six serial controls were flagged, and serial ran at 15.9 tok/s against the 20.88 tok/s clean baseline. Treat these as relative costs within one session, with noise of roughly ±10%, and not as throughput.

| Linear 4, three prompts | Exact | Round time vs native | Decode tok/s vs interleaved serial |
| --- | ---: | ---: | ---: |
| Native | 0/3 | 1.00 | 0.96 |
| One-row experts only | 1/3 | 1.38 | 0.72 |
| One-dispatch experts only | 1/3 | 1.25 | 0.79 |
| One-row QKV only | 0/3 | 1.15 | 0.84 |
| One-row head only | 0/3 | 1.05 | 0.94 |
| One-row output, router, messages or attention only | 0–1/3 | 0.91–1.00 | 0.99–1.09 |
| All seven one-row | **3/3** | 1.63 | 0.61 |
| All seven, one-dispatch experts | **3/3** | 1.52 | 0.66 |
| One-dispatch dense, experts and head, one-row router, messages and attention | **3/3** | **1.20** | **0.83** |

Upstream showed the same ordering. Its best exact set ran at 0.78 times interleaved serial and was exact on two of three prompts, the reasoning failure described above. Single corrections leave the stream inexact, so their timings include different continuations. The round-time ratio partly controls for that, since tokens per round stayed between 2.2 and 2.4.

To beat serial, the verifier must cost less than about 2.2 serial token-times per round, the observed tokens per round. With the first one-dispatch corrections it cost about 2.7. The expert kernel was the clear first target. The grouped kernel below removes most of that cost.

```sh
./inkling overhead --out runs/overhead.jsonl
./inkling overhead --input runs/overhead.jsonl
```

### With the row-exact grouped expert kernel

**The exact set now costs 1.06 times native per round, and exact linear 4 matched interleaved serial (1.01×).** A [focused rerun](../evidence/m5/overhead-grouped.json) timed native decoding, both one-dispatch expert kernels and both complete sets. Settings matched the first run, but this run used battery power throughout. All six serial requests were flagged, and serial ran at 16.3 tok/s with the machine warm and paging.

| Three prompts | Linear 4 exact | Round time vs native | Over serial | Upstream exact | Round time vs native | Over serial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 0/3 | 1.00 | 1.08 | 1/3 | 1.00 | 1.13 |
| Per-slot experts only | 1/3 | 1.29 | 0.83 | 0/3 | 1.27 | 0.93 |
| Grouped experts only | 1/3 | **1.00** | 1.06 | 0/3 | **1.05** | 1.11 |
| Full set, per-slot experts | **3/3** | 1.31 | 0.81 | 2/3 | 1.33 | 0.88 |
| Full set, grouped experts | **3/3** | **1.06** | **1.01** | 2/3 | **1.05** | **1.11** |

The expert correction no longer costs measurable time. The remaining 5–6% comes from one-row router products, message gates and attention. Exactness is now nearly free relative to native speculation. Native speculation on these 256-token responses averages only 2.2–2.3 tokens per round, though. It ran 8–13% faster than serial in this run and between 4% slower and 4% faster in the first. Upstream's 1.11× is not an exact result. Its reasoning stream diverged because this run did not include the chunked QKV rotation. **The 25% target therefore depends on more tokens per round, not on cheaper corrections.** That is step 5, expert-aware scheduling.

```sh
./inkling overhead --grouped --out runs/overhead-grouped.jsonl
```

## Batch-invariant kernels

Reading the pinned runtime shows why verification arithmetic differs from serial decoding on this M5:

| Operation | One token | Block of 2–8 tokens |
| --- | --- | --- |
| Expert gate/up and down | Periodic per-slot kernel, slots on the grid's second axis, 16 lanes | Grouped kernel, up to four routes per expert, different reduction |
| SwiGLU and rotation | Evolved kernel in a three-part configuration | One-part configuration |
| Attention and output projections | Evolved `dot` kernel, 16 lanes, one FMA chain per token and row | An older dense kernel |
| Vocabulary head | Evolved `dot` kernel, 8 lanes, four rows per thread | Transposed 8×8 SIMD-group kernel |

The new [invariant module](../src/inkbench/invariant.py) runs each block through the single-token configuration in **one dispatch per kernel**. For experts it launches the single-token kernel over all 8·T slots, so each slot executes the same code it would execute alone. For dense projections and the head it widens the evolved `dot` kernel to T accumulators while keeping its lanes, rows per thread and reduction. Router products, message gates and attention still run one row at a time, because batched router products are not bit-equal to one-row products.

### Expert projections: exact, but no cheaper

**The one-dispatch expert path matched one-row calls bit for bit in all 40 cases. The native grouped kernel differed in all 40.** Each case runs gate/up, the trellis output rotation, SwiGLU and down on a real packed layer (0, 6, 11 and 23) with synthetic FP16 activations. Widths were 2, 3, 4, 6 and 8 tokens, with either distinct experts per token or four of eight shared with the previous token. Layers 6 and 11 include NVFP4 down projections. All 32 expert sides in these layers use the periodic per-slot kernel for a single token, not the evolved kernel. [Raw results](../evidence/m5/invariant.json).

| Layer 6, median ms | Distinct experts · native | One row at a time | One dispatch | Four shared · native | One row at a time | One dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 tokens | 0.958 | 1.044 | 1.011 | 0.778 | 1.047 | 1.013 |
| 4 tokens | 1.974 | 2.031 | 1.965 | 1.195 | 2.017 | 1.947 |
| 8 tokens | 2.993 | 4.025 | 3.936 | 2.128 | 3.912 | 3.825 |

Each timing queues eight calls and divides the synchronized MLX evaluation time by eight, so most host dispatch cost overlaps the GPU. On the GPU the one-dispatch path costs about 0.5 ms per token per layer, the same as separate one-row calls. Each slot still reads its own expert's weights. The native grouped kernel decodes an expert once for up to four routes. That saves about 40% when tokens share half their experts and little when they share none.

**This bounds the strategy.** A batch-invariant expert kernel that keeps the per-slot arithmetic but shares weight decoding across routes to the same expert could at best approach native grouped cost. In the earlier 256-token replay, native linear 4 already ran at serial speed (22.4 tok/s) because acceptance fell. Exactness alone therefore cannot produce the 25% target on long responses. The gain must come from rounds that advance several tokens, from weight sharing across routes and from a cheaper verifier.

### Expert projections: exact at native grouped cost

The upstream grouped kernel decodes an expert once for up to four routes. Its helpers for the periodic formats call the same decode-and-dot routine as the single-token kernel. When compiled with the single-token lanes (16 for gate/up), four rows per thread and the per-slot accumulators, those formats already reproduced one-row bits. NVFP4 was the exception. The single-token helper widens weights and activations to `float4` and accumulates FP32 `dot` products. The grouped helper multiplies and adds in `half4` before converting. In the first run the grouped variant was exact on layers 0 and 23 and failed on most cases in layers 6 and 11, the layers with NVFP4 down projections.

[`invariant.grouped_kernel`](../src/inkbench/invariant.py) captures the upstream grouped source and swaps in an NVFP4 helper with the single-token expression, keeping one accumulator per slot. It changes nothing else and leaves the pinned runtime untouched. **The row-exact grouped kernel matched one-row calls in all 40 cases, and cost 0.94–1.03× the native grouped kernel.** Against the one-dispatch per-slot path it cost 0.57–0.60× at eight tokens with four shared experts, and 0.80–0.94× with distinct experts. [Raw results](../evidence/m5/invariant-grouped.json).

| Grouped ms over native ms | Distinct experts | Four shared |
| --- | ---: | ---: |
| Layer 0, 8 tokens | 0.999 | 1.021 |
| Layer 6, 8 tokens | 1.007 | 1.017 |
| Layer 11, 8 tokens | 1.013 | 1.030 |
| Layer 23, 8 tokens | 0.998 | 1.018 |

**The expert correction is now about as cheap as the native grouped kernel at kernel level.** The stream test is `--grouped` on parity and overhead. It compares native decoding, the one-dispatch set and the same set with grouped experts.

```sh
./inkling parity --suite dev --grouped --out runs/parity-dev-grouped.jsonl
./inkling overhead --grouped --out runs/overhead-grouped.jsonl
```

### Dense projections and the head: exact and cheap

**The invariant dense path matched one-token calls in all 35 cases**: QKV and output projections in layers 0, 6 and 23 plus the vocabulary head, at widths 2–8. [Raw results](../evidence/m5/invariant-dense.json). Two kinds of stage exist in this model:

- **Lookup-table stages** (QKV in most layers and the head) use `_make_dense_stage_kernel` for one token. Compiling it for T tokens with the single-token geometry (two rows per thread, eight SIMD groups) was exact and faster than every alternative. The head at 8 tokens took **5.49 ms, against 5.76 ms native and 26.8 ms one row at a time**. Here the native `matmul_rotated_f16` was also already exact. The decoder's head instead uses the transposed 8×8 path for 2–8 tokens, which the earlier projection controls showed is not.
- **Evolved stages** (all output projections and QKV in layer 6) were exact with T accumulators, and fast at two tokens (layer 6 output: 0.057 ms vs 0.058 native). At six and eight tokens the widened kernel slowed sharply, to 0.49 ms against 0.10 native, consistent with register spilling. The code now splits such blocks into exact token pairs. That variant has not been timed yet.

Unlike the experts, dense weights are shared by every token, so a single-token kernel widened to the block keeps most of the batching benefit.

```sh
./inkling invariant > runs/invariant.json
```

### Pre-load cooldown fix and 3-way matched 20-minute AC soaks

Earlier AC soaks loaded the 9.2 GB weights *before* sleeping through the 10-minute thermal cooldown, allowing macOS to evict 3–5 GB of weights before request 0 (which caused every request in the earlier 84-request AC serial soak to record `pageouts`). [`limits.soak`](../src/inkbench/limits.py) now cools down to `nominal` *before* loading the model while preserving the report schema.

Re-running all three modes across matched 1,200-second AC soaks (`context=19`, 256 tokens, 600-second pre-load cooldown) on the same quiet overnight host confirmed full weight residency and sustained throughput gains ([soak-ac-serial-v2.json](../evidence/m5/soak-ac-serial-v2.json), [soak-ac-exact-upstream.json](../evidence/m5/soak-ac-exact-upstream.json), [soak-ac-exact-m5.json](../evidence/m5/soak-ac-exact-m5.json)):

| Mode | Requests | Exact | Clean (`[]`) | Model paging | Sustained decode tok/s | 5-min windows (tok/s) | Left `nominal` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `serial` | 88 | 88/88 | 80 | 1 | 19.01 (19.05 clean) | `21.13 → 18.94 → 18.17 → 17.75` | 130.9 s |
| `exact-upstream` | 97 | 97/97 | 63 | 3 | 21.11 (21.46 clean) | `23.69 → 20.99 → 20.04 → 19.60` | 92.8 s |
| **`exact-m5`** | **106** | **106/106** | **64** | **0** | **23.09 (22.98 clean)** | **`25.77 → 23.23 → 21.92 → 21.35`** | **159.2 s** |

`exact-m5` sustained **+21.4%** higher throughput than `serial` (**+9.4%** over upgraded `exact-upstream`) with **zero model paging** across all 106 requests and stayed thermally `nominal` longer than both baselines.
