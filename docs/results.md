# Inkling 2 Mini on the 16 GB M5 Air

December 15–16, 2026 · 8 GPU cores · macOS 26.6.2 · MLX 0.32.5 · battery except where marked · [pinned LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant/tree/baf698cb094bc18e941d5726ae1f46e3ac9b898c)

**No sustained speedup cleared the benchmark rules.** Short responses made speculative decoding look fast. On a longer response the model accepted fewer proposals, and every tested speculative configuration eventually chose a different greedy token. System paging also disqualified all 14 long battery timings. These are development measurements.

## Phase 1 · Find the baseline

Each cell gives observed decode tokens/s across all six trials and the number of clean, exact trials in parentheses. Throughput pools tokens after the first chunk over decode seconds. The three native-length prompts cover code, reasoning and prose, with two repetitions apiece and a cap of 32 generated tokens. Width includes the anchor. Both columns use the tiled, byte-checked draft head.

| Decoder | [Default](../evidence/m5/default.json) | [Specialist](../evidence/m5/specialist.json) |
| --- | ---: | ---: |
| Serial | 22.6 (3) | 22.8 (3) |
| Upstream EAGLE-2 | 42.0 (2) | 34.3 (4) |
| Linear 2 | 30.3 (4) | 28.0 (3) |
| Linear 3 | 34.3 (3) | 31.0 (4) |
| Linear 4 | 38.6 (3) | 32.4 (4) |
| Linear 6 | 38.8 (3) | 31.3 (3) |
| Linear 8 | 34.2 (2) | 29.7 (2) |

All 84 matched serial on these prompts. Only 43 passed the memory and machine checks. The [stock head control](../evidence/m5/stock.json) used upstream's original lazy builder with the same 32-token prefill chunks and 64 MiB allocator cache. All 18 short outputs matched, seven timings passed. Its observed rates were 21.5 serial, 39.3 upstream and 36.1 linear 4. No arm had a full eligible sample. Two of four serial A/A pairs passed, both on the same prompt, too few to estimate a noise floor. The 128-token padded probe triggered the stop rule, so the largest clean context remains unknown.

### Replaying the terminal question

We used “Explain how black holes work.” with the normal thinking template, 19 input tokens and a 256-token output cap. The default process loaded in 5.73 seconds with about 2.95 GB of system swap growth. Its first request took another 4.22 seconds to emit a token. With the model resident, that same prompt took about 0.24 seconds to the first token. A fresh process can benefit from cached files. These measurements exclude time from the first token to the visible answer.

Default linear 4 observed 22.37 and 22.39 tokens/s against 22.44 and 22.49 for serial. Specialist linear 4 observed 20.25 against 22.24 serial. With the stock builder, linear 4 dropped from 19.86 to 14.40, serial from 20.34 to 16.20 and upstream from 20.77 to 18.28. Thermal state and system paging varied, so these observations cannot isolate throttling.

**The first mismatch was token 186 for linear 4 with either drafter and either tested builder, and token 24 for stock upstream.** Stock linear 3 also diverged at token 186. Ordinals here start at one. The data files use zero-based indices. We require the complete token sequence to match, including thinking and control tokens.

### Longer answers on AC power

We repeated the [default drafter screen on AC](../evidence/m5/ac-default.json) with 128 output tokens, two repetitions, and all seven modes. Only **8 of 36 speculative outputs** matched serial. All six serial controls matched. Each prompt and mode produced the same output hash on both repetitions. The short screen had stopped before the first disagreement in every case.

Numbers are the one-based positions of the first differing token. A check mark means equality through the cap. The last column used the separate 256-token terminal replay once per mode.

| Decoder | Code · 128 | Reasoning · 128 | Prose · 128 | Terminal · 256 |
| --- | ---: | ---: | ---: | ---: |
| Serial | ✓ | ✓ | ✓ | ✓ |
| Upstream EAGLE-2 | ✓ | ✓ | 65 | 24 |
| Linear 2 | 85 | 94 | 120 | 186 |
| Linear 3 | 85 | 94 | 120 | 186 |
| Linear 4 | 85 | 94 | 120 | 186 |
| Linear 6 | 122 | ✓ | 120 | 24 |
| Linear 8 | 122 | ✓ | 120 | 24 |

Every speculative mode failed on at least one development prompt and on the terminal replay. Serial remains the only exact baseline across these tests. Only one of the 42 screen timings passed all checks, and none of the seven long timings passed. Three records had unexplained gaps between the wall and inference clocks, including one screen trial. Thermal state ranged from nominal to fair. We kept all observations and report no AC speed ranking.

### Does changing drafters restore parity?

We ran a [separate specialist check on AC](../evidence/m5/ac-specialist.json) on December 16. It used one trial per prompt and mode. Four of 18 speculative trials matched at 128 tokens. Serial and all five linear decoders reproduced their respective default-drafter hashes on **all four prompts**, even where the linear result diverged from serial. Upstream's adaptive tree produced three different outputs.

| Drafter with upstream EAGLE-2 | Code · 128 | Reasoning · 128 | Prose · 128 | Terminal · 256 |
| --- | ---: | ---: | ---: | ---: |
| Default | ✓ | ✓ | 65 | 24 |
| Specialist | 70 | ✓ | ✓ | 186 |

The prose prompt gave the only complete, clean, exact specialist pair against serial. Upstream observed 21.64 tokens/s and serial 22.13. One prompt and one repetition give no reliable speed ranking. The specialist terminal run with upstream recorded no machine warnings and still diverged at token 186. This is an example of why the token and timing gates must operate independently.

### Does removing the drafter solve paging?

The [serial-only control](../evidence/m5/serial-only.json) loaded no drafter or proposal head. MLX reported a 12.71 GB recommended working set for this GPU, 8.71 GB active after load and a peak of 9.16 GB across the control. The process footprint at the start of the warmed idle period was 9.20 GB. System swap use grew by 2,561 MiB at load. A model fitting inside Metal's working-set recommendation does not ensure the whole machine fits in physical memory.

| Six-second idle control | System pageouts | System swapins | Process page-ins | Process disk reads |
| --- | ---: | ---: | ---: | ---: |
| Before model load | 4 | 539 | 0 | 0 |
| Model resident after warmup | 77 | 7,371 | 0 | 0 |

Eleven of 12 A/A timings were flagged even though this process recorded no page-ins or disk reads in those intervals. No complete A/A pair passed. All six short screen trials matched, with zero eligible timings. The 256-token replay regenerated the serial hash observed with the default drafter loaded. It recorded 84 process page-ins and 2,310,144 disk bytes read, with 276 system pageouts. The 128-token context probe again stopped the ladder. These controls show why system counters alone cannot attribute the source of paging. Keeping them as a conservative gate also prevents us from mistaking background contention for an optimization.

### How stable is the exact serial baseline?

**The three 256-token replays on AC averaged 20.88 decode tokens/s with a median 0.258 seconds to the first token.** All three qualified, reproduced the original serial output hash and reported nominal thermals. They generated 765 timed tokens in total after excluding the first token of each response.

| Serial-only AC test | Eligible | Observed result |
| --- | ---: | --- |
| 64-token consecutive A/A pairs | 7 of 9 pairs | Median gap 0.35%, maximum 0.64% |
| 64-token randomized screen | 4 of 6 trials | 21.04 tok/s across all six including flagged trials |
| 256-token terminal question | 3 of 3 trials | 20.93, 20.90 and 20.81 tok/s |
| 128-token padded input probe | 0 of 1 | System pageouts stopped the context ladder |

The [serial-only AC panel](../evidence/m5/ac-serial.json) used the same 32-token prefill chunks. Loading took 4.86 seconds with 839 MB of system swap growth. The first request took another 3.21 seconds to the first token and also flagged paging. Neither interval counts toward resident speed. Each long replay had zero process page-ins and disk reads. Peak MLX memory for those three requests reached 9,075 MB.

The [repeatability calculation](baseline.md#measure-serial-repeatability-on-ac) compares the faster and slower trial in each eligible pair. Three pairs came from code, two from reasoning and two from prose. Both arms together reached 21.11 tok/s. The two other pairs lost one arm each to machine warnings. These gaps describe adjacent short requests on three prompts. The long replays cover **one prompt on one load**, too little to establish sustained performance over a thermal cycle.

### Where are the context limits?

The [context ladder](limits.md) found that contexts through 8,192 tokens fit without model paging or swap growth. At 16,384 the model process paged in every attempt. Decode speed declined from 22.15 tok/s at 512 to about 21.1 at 4,096, 17.1 at 8,192 and 14.3 at 16,384. Strict-clean timings occurred only at 512 and 2,048, because the machine paged other applications even while the model was idle. The ladder now reports strict-clean and fit limits separately. The timing gate for benchmarks is unchanged. The [serial soak on battery](limits.md#sustained-throughput) stopped after 759 of the planned 1,200 seconds under swap pressure. All 50 requests matched the reference. Decoding ran at 21.4 tok/s while thermals stayed nominal for the first 90 seconds. It fell to about 17 tok/s once the fanless Air reached the "fair" state, even on requests without swap activity. The 20.88 tok/s baseline is therefore a cool-machine figure, and comparisons must share the same thermal history.

## Phase 2 · Explain the slowdown

![Linear 4 advances fewer tokens per round later in the same response](../evidence/m5/rounds.svg)

In the [instrumented replay](../evidence/m5/timeline.json), linear 4 committed 31 decode tokens in 11 rounds at 87 ms per round. The remaining 224 took 122 rounds at 85.7 ms per round. **63 of those 122 rounds advanced by only one token.** The cost of a round barely changed, while its average useful output dropped from 2.82 to 1.84 tokens. This single trace explains why a 32-token trial can overstate a longer response's speed.

Metal command buffer intervals covered 99.71% of serial, 98.75% of linear 4 and 95.65% of upstream decode wall time. Removing every uncovered gap in this linear 4 trace could save about 1.25% of elapsed time. Work within a GPU interval can include stalls. Host evaluation overlaps GPU execution and cannot be added to it.

A separate 16-token run forced graph boundaries around operator families. The three outputs matched. Shares below use summed positive GPU durations. Forcing evaluations changes execution, so these shares rank profiling targets and do not establish production wall-time savings.

| Operator family | Serial | Linear 4 | Upstream |
| --- | ---: | ---: | ---: |
| Expert gate/up and down | 52.8% | 67.1% | 72.6% |
| Attention projections | 21.6% | 13.5% | 10.0% |
| Attention kernel | 1.1% | 0.6% | 0.6% |
| Output head | 7.7% | 4.3% | 3.1% |

The remaining work includes the drafter where used, routing, normalization, activation, KV updates and unassigned commands. [Reproduce these runs](baseline.md) to investigate a different workload. Local traces retain generated IDs. The public exports omit them.

## How much more can expert reuse save?

The [routing replay](../evidence/m5/traffic.json) matched the output hashes, number of rounds and committed token counts of the independent GPU timeline for each decoder. It recorded all verification positions, including rejected proposals. The serial replay reproduced the winning token at each first mismatch. Its top-two softcapped logit gap was 0.01051 for the linear 4 divergence and 0.00814 for the upstream divergence. A small gap helps localize a failure. It does not excuse it.

| Decoder | Positions checked for 255 decode tokens | Modeled GB/token | Rate at 112.8 GB/s | Additional bytes saved by perfect reuse within a visit |
| --- | ---: | ---: | ---: | ---: |
| Serial | 255 | 2.143 | 52.6 tok/s | 0% |
| Linear 4 | 532 | 1.885 | 59.8 tok/s | 0% |
| Upstream | 377 | 1.587 | 71.1 tok/s | 1.43% |

The [byte model](../src/inkbench/diagnostics.py) adds packed expert weights per group of up to four assignments, dense projections and output head once per verification round, plus one FP16 key/value scan per layer visit. It uses the actual mixed-format slab offsets, 48 visits and each layer's attention window. Before the 32-token boundary, linear 4 required 1.312 modeled GB per committed token. Later it required 1.964. An entire round belongs to the window in which it starts.

The bandwidth column divides an earlier MLX 0.32.4 copy measurement by the modeled bytes. Serial achieved about 43% of this proxy rate in the instrumented replay. Neither the copy test nor the model measures physical DRAM traffic in the decoder. Cache reuse, extra reads, draft work, unmodeled tensors and compute costs all affect real execution. These rates are conditional estimates, not hardware limits.

A [repeat on the inference build](../evidence/m5/bandwidth.json) used MLX 0.32.5, AC power and three fresh processes. The 256 MiB medians were 122.08, 123.12 and 122.70 GB/s. Using the middle result by rank, 122.70 GB/s, gives 57.26 serial, 65.09 linear 4 and 77.32 upstream tokens/s under the same byte model. The earlier instrumented serial replay would reach approximately 39% of this proxy. The original column and routing export retain 112.8 GB/s for reproducibility. The sensitivity to the calibration is a reason to avoid interpreting either number as a physical ceiling.

The [upstream planner](https://github.com/ShinMegamiBoson/lookatmyquant/blob/baf698cb094bc18e941d5726ae1f46e3ac9b898c/runtime_mlx/inkling/fast_kernels.py#L3471-L3503) already groups four routes to an expert. Replacing the grouped count by one read per distinct expert leaves little additional traffic to remove here. This bound holds for the recorded routing decisions and the same set of verified positions. Reducing rejected verification work or speeding up the projections themselves could still help. The decoders eventually generate different continuations, so this table cannot rank exact performance.

## Which part of speculation changed the token?

**For both first mismatches, changing the history used to build the cache flipped the winner. Changing only the current batch shape left the winner unchanged.** This matters for an exact decoder. Simply checking a close call one token at a time on the existing speculative cache would still have returned the speculative token in both cases.

We [replayed](../src/inkbench/divergence.py) the original speculative stream through the differing round. We cloned its state before verification and rebuilt a second cache from scratch by running serial on the same tokens. Both histories had the same prefix, including the same anchor. With a fresh clone in each cell we then scored the common path one token at a time or verified the exact original block, including its rejected suffix. Every earlier decision in the round matched.

The [recorded values](../evidence/m5/divergence.json) are softcapped target logits for the serial token minus the speculative token. A positive number favors serial.

| First mismatch | Serial history, one step at a time | Serial history, original block | Speculative history, one step at a time | Speculative history, original block |
| --- | ---: | ---: | ---: | ---: |
| Linear 4, token 186 | +0.01051 | +0.01399 | −0.01632 | −0.01899 |
| Upstream, token 24 | +0.00814 | +0.00884 | −0.00307 | −0.00744 |

As controls we changed only draft values outside the causal path, preserving shape, and separately reran just the vocabulary projection on a single row. The first control left the entire selected logit vector unchanged. The second never changed the winning token. On the original block with speculative history, linear 4 changed the selected expert set at visit 33 (zero-based) compared with serial. Upstream changed no expert sets at this position. Both differed in hidden state after the first layer.

### Which state mattered?

With block shape fixed, we swapped the attention cache (keys and values, or KV) separately from the four short convolution histories at every layer visit. Both hybrids preserved the common earlier decisions. The winning token followed **the source of the KV cache** at both positions.

| History used for the original verification block | Linear 4 signed margin | Upstream signed margin |
| --- | ---: | ---: |
| Speculative KV, serial convolution | −0.02237 | −0.00883 |
| Serial KV, speculative convolution | +0.01833 | +0.00774 |

The [cache diagnostic](../src/inkbench/cache_probe.py) found equal active KV and convolution values immediately after prompt processing. Both first verification blocks were fully accepted. By the end of those blocks, the active KV buffers differed in 296,583 elements for linear 4 and 448,916 for upstream. There had been no rejection. This comparison ignores unused buffer capacity and treats signed zero as equal.

We then ran only layer zero from the same serial prompt state and compared the anchor token alone and in the exact first draft. These were the first unequal outputs among the recorded intermediates.

| First block | Last equal value checked | First unequal value checked | Largest absolute difference |
| --- | --- | --- | ---: |
| Linear 4, width 4 | Rotated gated attention output | Attention output projection including its output rotation | 0.00017304 |
| Upstream, width 6 | Rotated input to the fused projections | Fused Q/K/V, relative position and output gate projections | 0.00001144 |

For the next partially accepted block we checked all 48 visits against an independent slice of the pre-rollback KV state and a reconstruction of each three-position convolution history. Linear 4 kept two of four positions. Upstream kept three of eight. Both checks had zero unequal values. These measurements locate early numerical differences and test two linear rollback cases. They do not prove tree rollback correctness or that a single kernel accounts for either later flip.

### Which projections contribute to the difference?

In each of the two fully accepted blocks, we varied three operations independently. For each selected operation we fed one row at a time through the pinned runtime's single-token implementation. Everything else still ran as a block. The operations cover the five fused attention input projections (QKV), attention output and both expert projections. Each variant starts with a fresh clone of the serial prompt state.

| Single-row operations | Width 4 changed KV values | Width 6 changed KV values |
| --- | ---: | ---: |
| None | 296,583 | 448,916 |
| QKV | 320,188 | 478,035 |
| Output | 295,579 | 445,394 |
| Experts | 321,371 | 445,860 |
| QKV and output | 295,153 | 472,846 |
| QKV and experts | 297,285 | 477,065 |
| Output and experts | 273,613 | 443,821 |
| All three | **0** | **95,783** |

At width four, using all three single-row paths matched every recorded hidden value, active KV value and convolution value. The vocabulary projection still ran in a batch. Its raw logits differed in 764,189 of 800,232 values, with a maximum absolute difference of 0.01490. At width six, all three controls together left 401,593 unequal convolution values. The first unequal hidden snapshot was tap 19. Taps at loop restarts show the reset input to the next pass, so the first unequal tap need not be the first changed operation.

All [16 variants](../evidence/m5/projections.json) picked the same greedy tokens in these first blocks. The two unmodified runs reproduced the cache differences measured independently during the original replay. These controls isolate numerical behavior on two blocks. They are slow diagnostic substitutions and give no speed estimate.

### Can the block reproduce every serial score?

**Yes for these two blocks.** With the three projection controls above, we separately changed the vocabulary head, router matrix product and message gates between passes to their one-row shapes. The fully controlled blocks had zero differences across **2,000,580 raw vocabulary scores**, all 49 hidden snapshots and both types of active state. This is numerical equality on the observed arrays, counting either sign of zero as equal.

| Additional single-row operations | Width 4 unequal scores | Width 6 unequal scores | Width 6 first unequal hidden tap |
| --- | ---: | ---: | ---: |
| Head | 0 | 399,946 | 19 |
| Head and router | 0 | 399,943 | 39 |
| Head and message gates | 0 | 399,943 | 19 |
| Head, router and message gates | **0** | **0** | None |

The [full control](../evidence/m5/projections.json) compares native and single-row projections on the same incoming activations. At width six, three of the router's scores changed. At zero-based visit 17, a difference of 0.000061 in one score for row 4 left the selected experts unchanged but changed **all eight mixture weights**. Later, 573 values differed in the feed-forward message gate at visit 38. Treating equal expert IDs as equal expert contributions would have missed the first effect. At width four, a router score also differed but none of the mixture weights changed.

Each block begins at a clean prompt boundary. A full stream reuses the cache across repeated partial acceptances, changes attention algorithms at longer contexts and can branch. These block-level matches do not by themselves establish stream parity.

### Full stream parity

**Both controlled decoders reproduced the entire 256-token serial output and all 51,014,790 post-prefill vocabulary scores per decoder on the terminal prompt.** The [diagnostic](../src/inkbench/stream_probe.py) forces one-row calculations in the verifier. This isolates the arithmetic required for these matches at substantial extra cost. It leaves the normal inference commands unchanged.

| Decoder and control | First differing token | Byte-identical score rows / rows checked |
| --- | ---: | ---: |
| Linear 4, native | 186 | 0 / 185 |
| Linear 4, six projection controls | None | 236 / 255 |
| Linear 4, also control attention | None | **255 / 255** |
| Upstream, native | 24 | 0 / 23 |
| Upstream, six projection controls | 186 | 25 / 185 |
| Upstream, also control attention | None | **255 / 255** |

The [six passes](../evidence/m5/parity.jsonl) used the default drafter on AC. Each row has 200,058 raw active-vocabulary scores. We check the prefill token separately and hash every subsequent committed row through the first mismatch. The native streams reproduced the original output hashes. We also checked that the greedy winner of each captured row was the token actually emitted. Every pass had machine warnings, so none contribute to speed estimates.

With the six projection controls alone, linear 4 first differed on a score vector at a cache length of 256, including the 19-token prompt. At that length the [pinned attention dispatcher](https://github.com/ShinMegamiBoson/lookatmyquant/blob/baf698cb094bc18e941d5726ae1f46e3ac9b898c/runtime_mlx/inkling/fast_kernels.py#L6030-L6056) switches the one-token path to fused attention. A four-token block at this context uses a different path. Running attention in serial shape removed all 19 late differences.

For upstream we used the same approach and gathered each node’s keys and values in ancestor order. This preserves the serial order of the attention reduction even when another branch sits between parent and child. The full control verified 26 trees, committed 14 noncontiguous paths and advanced fewer tokens than the number of positions checked in 76 of its 126 rounds. The test covers actual partial commits and branches on one response. It gives a reference for testing future batched kernels. It does not establish exactness for every prompt or a viable performance improvement.

### Does it hold on other prompts, and what does it cost?

[On three development prompts](limits.md#parity-on-the-development-prompts), both decoders now reproduce serial decoding exactly: all six streams, every token and every score row. Two steps finished the job. A [grouped expert kernel with single-token arithmetic](limits.md#expert-projections-exact-at-native-grouped-cost) matched one-row bits in 40 of 40 cases at native grouped cost. A chunked QKV input rotation fixed the one remaining stream, upstream on the reasoning prompt. Its 16- and 32-wide blocks had switched to a 64-row rotation kernel. [Timed without readback](limits.md#with-the-row-exact-grouped-expert-kernel), the exact set costs 1.05–1.06 times native round time, against 1.31–1.33 with the per-slot expert kernel in the same session. Exact linear 4 matched serial measured in the same warm session (1.01×). Native speculation itself ran at 1.08–1.13 times serial in that session and 0.96–1.04 in the first timing run, at 2.2–2.3 tokens per round. The remaining gap to the 25% target is acceptance, not exactness.

## Can expert overlap explain the cost of a round?

**Yes, within this response.** On the linear 4 trace, every round verified the same number of positions. Even so, adding the number of distinct experts visited cut mean absolute timing error from 3.65 ms to 0.88 ms. These are explanatory measurements. A scheduler would need a low-cost prediction of routing before verification.

| Predictors of round time | Linear 4 · 133 rounds | Upstream · 122 rounds |
| --- | ---: | ---: |
| Verification kind, width and context | 3.649 ms | 2.754 ms |
| Same plus distinct experts per visit | 0.878 ms | 0.818 ms |
| Same plus four-route work units | 0.878 ms | 0.799 ms |
| Same plus grouped expert bytes | 1.294 ms | 1.067 ms |

We joined the independent routing and GPU traces only after checking the device configuration, prompt and output hashes, every yield size and every context offset. The [262 rows](../evidence/m5/rounds.csv) contain counts and yield-to-yield times. Routing was captured separately from time. Each count sums over 48 layer visits. The serial loop's asynchronous lookahead makes its yield intervals unsuitable for this analysis.

The [analysis](../src/inkbench/round_cost.py) holds out one of five contiguous time blocks, fits least squares on the other four and repeats. Each model has an intercept per verification kind and width and a shared linear context term. Each added predictor is tested separately. All models use the same rounds. Seven upstream rounds had a shape absent from the corresponding training fold and are excluded from all four scores. Scores pool absolute errors over the remaining individual rounds. [Per-fold errors](../evidence/m5/round-costs.json) show the distinct count helped across every fold.

Only 18 of 129 upstream rounds used more than four assignments to any one expert in a visit. Counting work units in place of distinct experts helped in three of five folds and reduced pooled error by only 0.018 ms. The difference is too small to favor a more complicated predictor on this evidence. These are instrumented samples with machine warnings, all from one prompt. They cannot establish a speedup or predict accuracy on a new prompt.

### Does it transfer to other prompts?

**Counting four-route work units reduced mean absolute timing error by 29.5% for linear 4 and 24.0% for upstream on different prompts.** These percentages describe prediction error. No decoding policy was changed.

We [fixed the scoring procedure](https://github.com/adrithk/inferenceoptimization/commit/de344b6) before collecting new data. The fitted coefficients used only the 256-token terminal replay. The transfer test ran the 128-token code, reasoning and prose cases, reconstructing the timing and routing data independently. All six mode and prompt combinations reproduced both earlier AC screen hashes. The join also verified width, branching flag, context offset and number of committed tokens in each round.

| Test case | Linear 4 · shape and context | Linear 4 · add units | Upstream · shape and context | Upstream · add units |
| --- | ---: | ---: | ---: | ---: |
| Code | 5.35 | 2.49 | 3.73 | 2.10 |
| Reasoning | 6.14 | 5.79 | 4.48 | 3.36 |
| Prose | 9.85 | 6.97 | 6.34 | 5.36 |
| **Pooled error, ms** | **7.38** | **5.20** | **5.09** | **3.87** |

The [observations](../evidence/m5/transfer.jsonl) cover 305 rounds. All 159 linear 4 rounds and 141 of 146 upstream rounds were scored. Five suffix-copy rounds had no matching training shape. No slow round was removed for latency. The baseline and extended models used identical subsets. [Full scores](../evidence/m5/transfer.json) include the alternative predictors. Upstream's distinct-expert count alone gave 4.24 ms error compared with 3.87 ms for work units. With width four the two counts coincide.

The training replay was on battery. The transfer runs used AC power and reported fair thermals. All three upstream timing runs flagged system pageouts. There are only three development prompts. Larger absolute errors show the danger of assuming a timing table learned on one response will predict another. The results justify testing a cheap estimate of expert work before scheduling. Counting the actual routes after execution cannot save the time already spent.
