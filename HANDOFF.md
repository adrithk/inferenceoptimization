# Handoff: context limits, exact speculation and batch-invariant kernels

For the main agent's review. Written December 17, 2026 by the Claude Code session (Opus 5.5) that did the work on December 16.

- **Repository:** https://github.com/adrithk/inferenceoptimization, branch `main`
- **Range:** started at `75f69f6`. All commits are pushed and listed at the end.
- **Machine:** MacBook Air M5 (Mac17,3), 8 GPU cores, 16 GB, macOS 26.6.2 (25G83), Python 3.12.14, MLX 0.32.5, mlx_lm 0.32.2
- **Pinned code:** runtime `baf698c`, weights `05d55f3`, drafter `066145a`. The pinned runtime under `.local/upstream` was not modified.
- **Public write-up:** [docs/limits.md](docs/limits.md). Summaries are in [README.md](README.md), [docs/results.md](docs/results.md) and the parity page of [evidence/index.html](evidence/index.html).

## Summary

1. **Both speculative decoders are now exact on all six development streams.** Linear 4 and upstream (tree) decoding reproduce the serial greedy decoder on the first code, reasoning and prose development prompts: all 256 tokens and all 255 post-prefill score rows. This uses a set of diagnostic controls (`stream_probe.ROTATED`) that patch the pinned runtime. It is not yet a production inference path.
2. **Exactness is now cheap.** With the new row-exact grouped expert kernel, the exact set takes 1.05–1.06× native round time. Exact linear 4 ran at 1.01× interleaved serial. The previous exact set took 1.31–1.33× in the same session.
3. **Speculation itself is the limit.** Native speculation advances 2.2–2.3 tokens per round on these 256-token responses. It ran at 0.96–1.13× serial across two timing runs. The 25% target needs more tokens per round (brief step 5), not cheaper exactness.
4. **Context limits.** Contexts through 8,192 tokens fit without model paging. At 16,384 the model process paged. Strict-clean timings occurred only at 512 and 2,048, because other applications were paged even while the model sat idle.
5. **Sustained speed.** A 20-minute serial soak on battery stayed exact (50/50). Decoding fell from 21.4 tok/s to about 17 tok/s once thermals left "nominal" at 90 s. The 20.88 tok/s baseline is a cool-machine figure.
6. **Nothing here is a benchmark.** Every model run was a diagnostic on a machine that was paging, partly on battery. No held-out prompt was used. Steps 5 and 6 have not started.

## Status against the brief

| Brief item | Status |
| --- | --- |
| 1. `INK_METAL_TEST=1 scripts/test.sh` | Done. 74 of 74 passed at the start. At `d184f71`, 80 of 80 pass with Metal enabled and none skipped. `336c06e` had one failure, fixed on December 17 (see Corrections). |
| 2. Phase 1: context limits and sustained thermals | Ladder done. One soak done, on battery with background apps running. An AC soak with fewer apps is still needed to set the sustained baseline and target. |
| 3. Phase 2: multi-prompt exactness and the cost of each correction | Done on the three development prompts, with two timing runs. |
| 4. Batch-invariant Metal kernels, experts first | Done as diagnostic kernels in `src/inkbench/invariant.py`: a row-exact grouped expert kernel, single-token-geometry dense and head kernels, and a chunked QKV rotation. They run only through the probe harness. |
| 5. Expert-aware speculative scheduling | Not started. |
| 6. Held-out benchmark of the strongest candidate | Not started. The benchmark harness cannot apply the exact set yet. |

## Results

### Context ladder

Serial decoder, no drafter, AC power. Each attempt used the first development coding prompt padded with the deterministic archive log, generated 64 tokens and followed a 10-second idle sample. Evidence: [ladder.json](evidence/m5/ladder.json).

| Context | Attempts | Clean | Fit | Verdict | Time to first token | Prefill tok/s | Decode tok/s | Peak MLX |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 512 | 1 | 1 | 1 | clean | 5.2 s | 98.1 | 22.15 | 9,228 MB |
| 1,024 | 3 | 0 | 3 | background only | 10.5 s | 97.5 | 21.63 | 9,398 MB |
| 2,048 | 3 | 1 | 3 | clean | 21.0 s | 97.3 | 21.47 | 9,552 MB |
| 4,096 | 3 | 0 | 3 | background only | 43.3 s | 94.6 | 20.46 | 9,663 MB |
| 8,192 | 3 | 0 | 3 | background only | 100.0 s | 81.9 | 17.08 | 9,848 MB |
| 16,384 | 3 | 0 | 0 | model paging | 220.2 s | 74.4 | 14.29 | 10,295 MB |

The fit limit is 8,192. Every repeated attempt reproduced the same output hash. Decode rates pool all attempts. At 4,096 one slow attempt (19.24 tok/s) pulled the pooled rate below the typical 21.1.

**Method change to review.** The [first ladder](evidence/m5/ladder-strict.json) used the old rule and stopped at 512. All three of its attempts had system pageouts but no process page-ins, disk reads or swap growth. Idle intervals with the model loaded showed 25 and 9 pageouts in 10 seconds. The ladder now classifies each attempt with `limits.pressure` as model, growth, background or clean. It retries up to three times and stops only after a length where every attempt was model or growth. It reports a strict-clean limit and a fit limit separately. The benchmark timing gate is unchanged: a background-only attempt still never contributes a timing.

### Soak

Serial decoder, no drafter, battery power, "Explain how black holes work." (`study.REPLAY`) with a 256-token cap. The run began with a 10-minute idle cooldown and a wait for nominal thermals. Evidence: [soak.json](evidence/m5/soak.json).

- All 50 requests were exact. The run stopped at 759 s, short of the planned 1,200 s, under the swap rule: two consecutive requests each had more than 16,384 swapouts.
- Requests ran back to back. Prefill and decoding filled 99.6% of the elapsed time.
- Thermals left "nominal" at 90 s and stayed "fair".

| Requests | Count | Pooled decode |
| --- | ---: | ---: |
| Nominal thermals (first 90 s) | 6 | 21.44 tok/s |
| "Fair", no swapouts | 36 | 17.66 tok/s |
| "Fair", no swapouts, after 300 s | 23 | 17.07 tok/s |
| "Fair", with swapouts | 8 | 15.34 tok/s |
| All | 50 | 17.61 tok/s |

The five-minute windows ran at 19.24, 16.58 and 16.61 tok/s, so the last ran at 0.86× the first.

- Only 2 of 50 requests passed the strict timing gate. System pageouts flagged 47 of 50.
- 29 requests read pages into the model process: 19 with page-ins and 10 with disk reads only. Apart from the first request, each read under 5 MB.
- The first request reread 4.7 GB, because the model had been paged out during the cooldown. Its time to first token was 17 s. Afterward it ranged from 0.24 to 0.41 s, with a median of 0.31 s.
- The decline is thermal: requests without swap activity slowed as well. Paging costs roughly another 2 tok/s on the requests it hits.

**Target decision needed.** The provisional 26.1 tok/s target is 25% above the cool 20.88 tok/s. A 25% sustained gain over this soak would be about 21.3–22 tok/s. I suggest setting the target after an AC soak with fewer background apps, and comparing candidates only from the same thermal history. A candidate measured cool against a warm baseline would look about 25% faster from thermals alone.

### Kernel bit-checks

Each case runs one block on a real packed layer with synthetic FP16 activations and routes and compares the bits with one-row calls. It then times the median of 11 repetitions of 8 queued calls. Expert cases cover gate/up, the trellis output rotation, SwiGLU and down on layers 0, 6, 11 and 23. Layers 6 and 11 have NVFP4 down projections. Widths are 2, 3, 4, 6 and 8 tokens, each run twice: with distinct experts, and with four of eight experts shared with the previous token.

| Kernel | Bit-equal to one-row calls | Cost |
| --- | --- | --- |
| Native grouped experts | 0 of 40 | Reference |
| One-dispatch per-slot experts (`invariant_experts`) | 40 of 40 | About the same as separate one-row calls. Layer 6 at 8 tokens: 3.94 ms against 2.99 native with distinct experts, 3.83 against 2.13 with shared experts. |
| **Row-exact grouped experts (`grouped_experts`)** | **40 of 40** | **0.94–1.03× native grouped.** At 8 tokens it costs 0.57–0.60× the per-slot path with shared experts and 0.80–0.94× with distinct experts. |
| Dense stages and head (`invariant_dense`, `invariant_head`) | 35 of 35 (native was already exact in 15) | Head at 8 tokens: 5.49 ms against 5.76 native and 26.8 one row at a time. Lookup-table stages cost the same as native. Evolved stages at 6–8 tokens slowed sharply (layer 6 output at 8 tokens: 0.495 ms against 0.096), so they now run in token pairs. The pair version has not been timed at kernel level. |

Evidence: [invariant.json](evidence/m5/invariant.json), [invariant-grouped.json](evidence/m5/invariant-grouped.json), [invariant-dense.json](evidence/m5/invariant-dense.json).

**Why the grouped kernel was inexact, and the fix.** For the periodic formats, the upstream grouped helpers already call the same decode-and-dot routine as the single-token kernel. Compiled with the single-token configuration, they reproduced one-row bits: 16 lanes for gate/up, 8 for down via `gcd(n/16, 16)`, four rows per thread and one accumulator per slot. NVFP4 was the exception. The single-token helper `umoe_f7_c1` (upstream `fast_kernels.py`, around line 2046) widens weights and activations to `float4` and accumulates FP32 `dot` products. The grouped helpers `umoe_pp7_c1` to `umoe_pp7_c4` multiply and add in `half4`. `invariant.grouped_kernel` captures the upstream grouped source and replaces those four helpers with `invariant._pp7_exact`. The replacement uses the single-token expression, lane mapping and shuffle order. The kernel compiles under a new name, so it never collides with the cached original.

### Development-prompt parity

Default drafter, the first development prompt in each domain at native length (39–61 tokens), 256-token cap and 32-token prefill chunks. Controls are entered after prefill. Each cell gives the first differing token (✓ when all 256 matched), then unequal score rows over rows compared.

| Prompt · decoder | Native | Six projection controls | Plus one-row attention | One-dispatch dense, experts and head (`ALL_INVARIANT`) | Same with grouped experts (`GROUPED`) | Plus chunked QKV rotation (`ROTATED`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code · linear 4 | 84 · 84/84 | ✓ · 41/255 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 |
| Code · upstream | 131 · 131/131 | 144 · 88/144 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 |
| Reasoning · linear 4 | 93 · 93/93 | ✓ · 61/255 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 |
| Reasoning · upstream | ✓ · 255/255 | ✓ · 252/255 | 161 · 137/161 | 161 · 137/161 | 161 · 137/161 | **✓ · 0/255** |
| Prose · linear 4 | 119 · 119/119 | ✓ · 39/255 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 |
| Prose · upstream | 64 · 64/64 | 76 · 42/76 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 | ✓ · 0/255 |

Evidence:

- [parity-dev.jsonl](evidence/m5/parity-dev.jsonl): native, the six projection controls, plus one-row attention, the `INVARIANT` set and a failed first all-invariant set
- [parity-dev-invariant.jsonl](evidence/m5/parity-dev-invariant.jsonl)
- [parity-dev-grouped.jsonl](evidence/m5/parity-dev-grouped.jsonl)
- [parity-dev-rotated.jsonl](evidence/m5/parity-dev-rotated.jsonl)

The first two runs used AC power and the last two battery.

Four sources of batch dependence were found and controlled this session:

1. **Router.** MLX batched matrix-vector products `(T,1,K) @ W.T` differ from one-row `(1,K) @ W.T` products at every tested width. The exact set keeps one-row router products (`router`). The batched `invariant_router` control stays in the code as a documented negative result.
2. **Head rotation.** The head's input rotation switches kernels once n_signs × T reaches 64, which is 8 tokens with eight sign blocks. `head_rows` rotates at most 7 tokens per call.
3. **QKV input rotation.** `rht_in_2304_fast` with five sign sets produces 5·T rows. It switches to a 64-row SIMD-group kernel at T ≥ 13 (upstream `fast_kernels.py:354`, called from `model.py:2190–2211`). A single token produces five rows and always uses the per-row kernel. `invariant.rotate_rows` splits such blocks into chunks of at most 12 tokens and rebuilds the sign-major `[n_signs, T, 2304]` layout.
   - This fixed the last inexact stream: upstream on the reasoning prompt, the only stream that verified 16- and 32-token blocks.
   - The control changes arithmetic only for blocks of 13 or more tokens, so that stream must have contained them.
4. **NVFP4 grouped arithmetic.** See the kernel bit-checks.

Equal tokens do not imply equal arithmetic. Natively, upstream on the reasoning prompt kept every token while all 255 score rows differed.

### What exactness costs

Both runs loaded the default drafter, applied controls after prefill and used 256-token caps. They read nothing back, interleaved two serial requests per prompt and shuffled the order with seed 2612. Each cell is one request per prompt, so treat differences under about 10% as noise. The "Exact" column counts only token-identical streams (`first_difference` is None). Score identity comes from the parity runs above.

**Run 1** ([overhead.json](evidence/m5/overhead.json)): 15 conditions per decoder, 96 requests. Power switched from AC to battery after 67 requests. All six serial requests were flagged, and serial ran at 15.93 tok/s. Linear 4:

| Controls | Exact | Round time vs native | Decode vs interleaved serial |
| --- | ---: | ---: | ---: |
| Native | 0/3 | 1.00 | 0.96 |
| One-row experts only | 1/3 | 1.38 | 0.72 |
| One-dispatch per-slot experts only | 1/3 | 1.25 | 0.79 |
| One-row QKV only | 0/3 | 1.15 | 0.84 |
| One-row head only | 0/3 | 1.05 | 0.94 |
| Output, router, messages, attention, dense or invariant head alone | 0–1/3 | 0.91–1.00 | 0.99–1.10 |
| Six projection controls | 3/3 | 1.59 | 0.62 |
| All seven one-row | 3/3 | 1.63 | 0.61 |
| All seven with one-dispatch experts | 3/3 | 1.52 | 0.66 |
| `ALL_INVARIANT` | 3/3 | 1.20 | 0.83 |

**Run 2** ([overhead-grouped.json](evidence/m5/overhead-grouped.json)): 5 conditions per decoder, 36 requests, battery. All six serial requests were flagged, and serial ran at 16.31 tok/s.

| Controls | Linear 4 exact | Round time vs native | Vs serial | Tokens per round | Upstream exact | Round time vs native | Vs serial | Tokens per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 0/3 | 1.00 | 1.08 | 2.23 | 1/3 | 1.00 | 1.13 | 2.20 |
| Per-slot experts only | 1/3 | 1.29 | 0.83 | 2.21 | 0/3 | 1.27 | 0.93 | 2.30 |
| Grouped experts only | 1/3 | 1.00 | 1.06 | 2.21 | 0/3 | 1.05 | 1.11 | 2.30 |
| `ALL_INVARIANT` | 3/3 | 1.31 | 0.81 | 2.23 | 2/3 | 1.33 | 0.88 | 2.30 |
| **`GROUPED`** | **3/3** | **1.06** | **1.01** | 2.23 | 2/3 | **1.05** | 1.11 | 2.30 |

Upstream's 2/3 misses the reasoning stream, which needs the rotation control that run 2 did not include. `ROTATED` itself has not been timed. It changes only blocks of 13 or more tokens. `./inkling overhead --grouped` now includes it.

**Break-even arithmetic.** A round's cost in serial token-times equals tokens per round divided by speed relative to serial. Exact linear 4 costs 2.23 / 1.01 ≈ 2.21 serial token-times for its 2.23 tokens. At that cost, 1.25× serial would need about 2.76 tokens per round. This is only indicative, because cost per round grows with block width.

## What was built

### New modules

- **`src/inkbench/limits.py`**
  - `pressure()` classifies a request's host flags.
  - `ladder()` and `soak()` run the measurements.
  - `ladder_report()` and `soak_report()` build public exports without token IDs.
  - CLI: `python -m inkbench.limits ladder|soak FILE`.
- **`src/inkbench/overhead.py`**
  - `collect()` interleaves serial requests with each decoder and control set, after one warm pass per condition.
  - `report()` gives, per condition: exactness, decode rate, speed over serial, ms per round, round time over native and tokens per round.
  - `CONDITIONS` is the full list (15). `FOCUS` is the grouped follow-up (6, including `ROTATED`).
- **`src/inkbench/invariant.py`**: single-token-configuration kernels and their measurement.
  - `direct_side`: per-slot single-token expert kernel.
  - `grouped_kernel`, `_pp7_exact` and `grouped_side`: row-exact grouped experts.
  - `rotate_rows` and `direct_swiglu`.
  - `dense_rows`: the evolved `dot` kernel with T accumulators, split into pairs above 2 tokens.
  - `lut_rows` and `head_rows`.
  - `project`, `measure` and `dense_measure`.

### Changed modules

- **`src/inkbench/projection_probe.py`**
  - `row_control` gained the controls `invariant_dense`, `invariant_head`, `invariant_experts`, `grouped_experts`, `invariant_router` and `rotation`.
  - It rejects two controls for the same operation.
  - `expected_calls()` gives the exact number of intercepted calls per verified block.
- **`src/inkbench/stream_probe.py`**
  - New control sets: `FULL`, `INVARIANT`, `ALL_INVARIANT`, `GROUPED` and `ROTATED`.
  - `suite_run()` runs the first development prompt in each domain.
  - `check_stream()` raises `incomplete row controls` when the counted calls differ from `expected_calls()`.
- **`src/inkbench/cli.py`**
  - New commands: `limits`, `overhead` and `invariant`. `soak` now runs `limits.soak`.
  - `parity --suite dev` takes an optional `--grouped`.
  - New flags: `--attempts`, `--cooldown`, `--grouped` and `--input`.
- **`src/inkbench/bench.py`**: the old `soak()` was removed.
- **`src/inkbench/report.html`**: the static development-parity table on the dashboard's parity page.
- **Tests**: `tests/test_limits.py` (3 tests) and `tests/test_overhead.py` (3 tests).

### How the exact set is applied

`projection_probe.row_control(mx, model, families)` is a context manager. It replaces pinned-runtime functions with `unittest.mock.patch.object` and counts the calls it intercepts. `stream_probe.check_stream` enters it after prefill. `ROTATED` contains:

| Control | Patched function | Replacement |
| --- | --- | --- |
| `invariant_dense` | `DenseStage.matmul_rotated_f16` and `matmul_rotated_sg8_f16` | `invariant.dense_rows` or `lut_rows`: the single-token kernel for the whole block |
| `grouped_experts` | `PackedMoE._project_fast` | `invariant.project` with `grouped_side` |
| `router` | `PackedMoE.forward_fast_fused_prerot` | Router logits one row at a time |
| `messages` | The three `_msg_*_compiled` gates | One row at a time |
| `invariant_head` | `PackedLMHead._ordered_logits` | `invariant.head_rows` |
| `attention` | `gqa_relpos_sinks_sdpa_fast` | One query row at a time over the serial key and value order. Tree paths are gathered in ancestor order. |
| `rotation` | `rht_in_2304_fast` | `invariant.rotate_rows` for T > 1 |

Expected intercepted calls per block:

- 96 for `invariant_dense`
- 48 for the expert and other per-visit controls
- 1 for the head
- 48 for `rotation`, or 49 when no head control is active

## Decisions to review

1. The fit-based ladder stop rule and the pressure classes it relies on.
2. The soak stop rule: two consecutive requests above 16,384 swapouts. It ended the soak at 759 s instead of 1,200 s.
3. The proposal to revise the target from 26.1 tok/s to about 21.3–22 tok/s sustained, pending an AC soak.
4. The exactness criterion: token IDs and per-row raw score hashes against the serial decoder. Prefill chunk 32 is part of the reference.
5. Keeping the exact set as diagnostic patches for now. Before step 6 it needs a path the benchmark harness can use.
6. Keeping the router one row at a time. A batch-invariant batched router product might remove part of the remaining 5–6%.

## Caveats and open risks

- **No benchmark data.**
  - Every model run was a diagnostic, and the machine paged other applications throughout. The Claude and ChatGPT desktop apps, several Claude Code processes and Wispr Flow stayed open; I did not close them.
  - Power was AC for the ladder and the first parity runs, then battery. Thermals were "fair" in every timing run.
  - Interleaved serial ran at 15.9 and 16.3 tok/s, against the 20.88 tok/s clean baseline.
- **Narrow exactness coverage.**
  - Covered: three prompts × two decoders × 256 tokens, the default drafter, short prompts (39–61 tokens) and 32-token prefill chunks.
  - Not covered: long contexts, other drafters, the held-out suite or other token caps.
  - The one-row attention control has only been checked on these short contiguous histories.
- **Untimed pieces.** `ROTATED` has not been timed. The pair-split evolved dense kernel has not been timed at kernel level. End-to-end timings of `ALL_INVARIANT` and `GROUPED` already include the pair split.
- **Rotation call count.** Every model run had a head control, so the count without one (49 per block) is covered only by a unit test.
- **Pass-through in `rotate`.** The `rotate` wrapper in `row_control` passes calls whose `T` is None straight through. The decode path always passes T, and the call-count assertion would catch a missed block. A direct caller that omits T would not be controlled, though.
- **Fragile kernel capture.** `grouped_kernel` swaps out `mx.fast.metal_kernel` during the capture, which is not thread-safe. It also splices strings into the upstream source. It depends on the pinned runtime and needs rechecking if upstream changes.
- **NVFP4 table order.** `_pp7_exact` reads weights through the grouped kernel's paired-nibble table `tg_e2m1p`. It matches the single-token nibble decode only if each entry holds the low nibble first, then the high nibble. The 40-of-40 bit checks support this, but it deserves a code read.
- **Synthetic kernel inputs.** Kernel-level timings use synthetic activations and routes. Expert sharing in real decoding will differ.

## Corrections made while writing this handoff (December 17)

- **A test was failing at `336c06e`.**
  - I had added the parity table to `evidence/index.html` by hand, so `test_report.OfflineReport.test_asset_matches_published_data` failed (79 of 80 passed). My earlier report that all 80 tests passed did not hold for that commit.
  - The table now lives in the template `src/inkbench/report.html`, and the generated page matches the committed page byte for byte.
  - At `d184f71`, all 80 tests pass with Metal enabled.
- **Doc numbers corrected against the evidence:**
  - Grouped against per-slot expert kernels at 8 tokens with shared experts: 0.57–0.60×, not 0.57–0.65×.
  - The exact set before the grouped kernel: 1.31–1.33× in the same session, not "1.20–1.33". The 1.20 came from the first run.
  - Native speculation: 1.08–1.13× serial in run 2 and 0.96–1.04× in run 1, not a flat 8–13% gain.
  - Soak duty: "GPU busy 99.6%" was really the share of elapsed time spent in requests.
  - Soak paging and time to first token now match the export.
  - First timing run: 30 speculative requests per prompt, not 28. The switch from AC to battery is now noted.
  - `docs/limits.md` no longer says the router uses batched products. Its header no longer claims AC power for every run.
  - The README no longer says every dense stage costs the same as native.
- My closing chat summary repeated the 0.57–0.65× and 1.20–1.33× figures and the 8–13% gain. The values above are correct.

## Recommended next steps

1. **AC soak.** This needs the user to plug in and close background applications. Then set the sustained baseline and target.

   ```sh
   ./inkling soak --drafter none --mode serial --context 0 --out runs/soak-ac.jsonl
   ```

2. **Time `ROTATED`** and the grouped set again on AC:

   ```sh
   ./inkling overhead --grouped --out runs/overhead-rotated.jsonl
   ```

3. **Step 5: expert-aware scheduling.**
   - Start from an oracle bound. Given the exact verifier's cost as a function of block width and distinct experts, find the best tokens per round each prompt allows.
   - Then test whether a cheap route prediction recovers part of that bound.
   - Earlier work found that counting distinct experts per round cut round-time prediction error from 3.65 ms to 0.88 ms on one trace.
   - The routing input is private, in `runs/dec15/routes.jsonl`.
4. **Make the exact set benchmarkable.** Only `overhead.py` and the probes can apply `row_control` today. The benchmark harness needs an option that applies a control set after prefill, with the usual timing gate.
5. **Step 6.** Benchmark the strongest exact candidate against serial decoding on the held-out suite, on AC, with matched thermal history.

## Files

### Public evidence (`evidence/m5/`, no token IDs)

| File | Contents | Produced by |
| --- | --- | --- |
| `ladder.json` | Fit-based ladder | `python -m inkbench.limits ladder runs/dec16/ladder-serial2.jsonl` |
| `ladder-strict.json` | First ladder, old stop rule | Same command on `runs/dec16/ladder-serial.jsonl` |
| `soak.json` | Soak | `python -m inkbench.limits soak runs/dec16/soak-serial.jsonl` |
| `invariant.json` | Per-slot expert bit checks and timings | Copy of `runs/dec16/invariant.json` |
| `invariant-grouped.json` | The same, plus the row-exact grouped kernel | Copy of `runs/dec16/invariant-grouped2.json` |
| `invariant-dense.json` | Dense and head checks | Copy of `runs/dec16/invariant-dense.json` |
| `parity-dev.jsonl`, `parity-dev-invariant.jsonl`, `parity-dev-grouped.jsonl`, `parity-dev-rotated.jsonl` | Development-prompt parity | Copies of the run files with the same names, except that `parity-dev-rotated.jsonl` comes from `parity-dev-rotated2.jsonl` |
| `overhead.json`, `overhead-grouped.json` | Correction timing | `./inkling overhead --input runs/dec16/overhead.jsonl`, and the same for `overhead-grouped.jsonl` |

Every copy is byte-identical to its run file, and every report regenerates exactly from its run file. `grep -c '"ids":'` returns 0 for every file in `evidence/m5/`.

### Local only (gitignored)

- **`runs/dec16/`**: this session's run files.
  - `soak-serial.jsonl` contains token IDs and must stay out of Git.
  - `invariant-grouped.json` is the first grouped check, which failed on NVFP4.
  - `parity-dev-rotated.jsonl` stopped at the call-count assertion, before `expected_calls` was fixed.
  - `parity-dev-aborted.jsonl` is an aborted attempt that was never used.
- **`.local/dec16-*.log`**: console logs of the model runs.

## Reproduce

Run one model process at a time.

```sh
INK_METAL_TEST=1 scripts/test.sh
./inkling limits --drafter none --mode serial --context 512 1024 2048 4096 8192 16384 --tokens 64 --attempts 3 --idle-seconds 10 --out runs/ladder.jsonl
./inkling soak --drafter none --mode serial --context 0 --out runs/soak-serial.jsonl
./inkling invariant > runs/invariant.json
./inkling invariant --modes dense > runs/invariant-dense.json
./inkling parity --suite dev --out runs/parity-dev.jsonl
./inkling parity --suite dev --grouped --out runs/parity-dev-grouped.jsonl
./inkling overhead --out runs/overhead.jsonl
./inkling overhead --grouped --out runs/overhead-grouped.jsonl
./inkling overhead --input runs/overhead-grouped.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.limits ladder runs/ladder.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.limits soak runs/soak-serial.jsonl
```

## Commits

| Commit | Change |
| --- | --- |
| `0cddcb8` | Retrying context ladder, full-record soak, development parity, correction timing and batch-invariant kernel controls |
| `857932e` | Bit-check batch-invariant expert, dense and head kernels on real packed layers |
| `102662b` | Full-stream parity on three development prompts; fix head rotation and router invariance |
| `33b97c1` | Time each exactness correction during decoding |
| `1390f86` | Summarize Phase 2 parity and correction costs; grouped single-token-geometry expert variant |
| `2fe4d5c` | 20-minute serial soak |
| `33bbe8a` | Row-exact grouped expert kernel |
| `f24b3cf` | Document the grouped kernel |
| `4656b78` | Grouped experts keep full-stream parity |
| `8ede67e` | Chunked single-token QKV rotation control |
| `f6e64c4` | Time the grouped exact set; fix the rotation call count |
| `336c06e` | Chunked rotation makes all six streams exact; docs and dashboard |
| `d184f71` | Move the dashboard table into the template, fixing the failing test; doc corrections |
| Latest | This handoff and the remaining doc corrections |
