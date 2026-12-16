# Resident baseline and profiling

## Run a conversation

```sh
./inkling chat --direct --tokens 512
```

Chat loads the model once and streams each answer. It retains the text of the conversation in memory, re-encodes visible turns each time and creates fresh KV state for each response. The default input budget is 2,048 tokens. Set `--history-tokens` to adjust it. Chat drops the oldest complete turn when the budget would be exceeded. Use `/clear` to start over and `/quit` to release the model. There is no chat log on disk. Default decoding uses linear width 4 and 32-token chunks. Use `--mode serial --drafter none` for a standalone reference session.

## Compare baseline decoders

Use a new output path per run. Close other model processes first.

```sh
./inkling study --out runs/default-study.jsonl --context 128 512 2048 4096
./inkling study --drafter specialist --aa-pairs 0 --long-reps 1 --out runs/specialist-study.jsonl
```

Each study loads the packed model and one drafter once. It records load and first-request latency, warms each mode, generates separate serial references, then randomizes the order of prompt and mode trials. The short screen runs two repetitions of three original development prompts with a 32-token cap. It compares serial, LookAtMyQuant’s default EAGLE-2 and fixed widths 2, 3, 4, 6 and 8. Width includes the anchor. The optional A/A check uses two consecutive serial runs per pair. The longer replay compares serial and linear width 4 on the same black-hole question at a 256-token cap. Replay order reverses between repetitions.

All baseline modes call the pinned upstream generation loops. The harness sets the same 64 MiB MLX reusable buffer limit and 32-token prompt chunk size for each. The tiled proposal head is the default. Use `--stock-head` to include the upstream lazy head construction instead. Model loading, first request and prefill are separate from steady decode. Throughput is generated tokens after the first chunk divided by elapsed decode seconds including final synchronization. The hardware, power and VM snapshots are taken outside that clock.

Keep every trial, including failed ones. A timing is ineligible on a token mismatch, swap growth, swapouts, pageouts, over 1,024 swapins, a power transition or critical thermals. Repeated heavy swapping or serious thermal pressure stops the screen. The context probe stops at the first flagged length for each mode. An incomplete set of clean pairs cannot support a winner. The screen is for development. A claim about sustained speed requires longer testing.

## Diagnose GPU activity

```sh
scripts/timeline.sh
./inkling timeline --out runs/timeline.jsonl
```

This separate worker builds on the macOS SDK and Command Line Tools. The native helper registers Metal completion handlers by wrapping the concrete command buffer class's commit method within the diagnostic process. Its lifetime ends with that process. Benchmark and chat processes never load the helper. Each buffer yields a submission time and GPU start and end timestamps. Coverage is the union of GPU intervals within the synchronized wall-time window. This can include GPU stalls. Device utilization samples from IORegistry include all processes on the machine.

The first pass preserves normal graph boundaries, counts MLX evaluation calls, samples GPU utilization and records committed tokens per round. Host evaluation time overlaps GPU work. The second pass forces evaluation around operator families and assigns command buffers by their submission time. This changes concurrency and command counts. Use the resulting shares to prioritize profiling targets. Unattributed work includes normalization, KV updates, residual operations and evaluation overhead. These diagnostics do not qualify as throughput measurements.

## Reproduce the stock control and public exports

Use the [results](results.md) to compare the screens. The stock control also runs long replays with EAGLE-2 and linear 3. Generate each report from its own completed local file.

```sh
./inkling study --stock-head --modes serial upstream linear4 --aa-pairs 0 --long-reps 2 --long-modes linear4 serial upstream linear3 --out runs/stock-study.jsonl
export PYTHONPATH=src
.venv/bin/python -m inkbench.results screen runs/default-study.jsonl
.venv/bin/python -m inkbench.results screen runs/specialist-study.jsonl
.venv/bin/python -m inkbench.results screen runs/stock-study.jsonl
.venv/bin/python -m inkbench.results timeline runs/timeline.jsonl
```

The exporter checks output hashes and the short screen schedule. A missing matched rate means at least one observation was ineligible. Diagnostic rates include all observations so the table cannot silently select the cleanest subset.

## Count model traffic separately

```sh
./inkling traffic --out runs/traffic.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.results traffic runs/traffic.jsonl
```

The routing worker records expert selections for each layer visit and replays the serial prefix at the first mismatch. It forces array reads. Use the separate timeline for round durations and the normal study for wall-clock speed. Each routing export checks the serial reference, contexts, output hashes and totals before aggregating.

## Isolate model memory from background VM activity

```sh
./inkling study --drafter none --idle-seconds 6 --context 128 512 2048 4096 --aa-pairs 6 --long-reps 1 --out runs/serial-only.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.results screen runs/serial-only.jsonl
```

With no drafter, the cold request, A/A checks, development screen, long replay and context ladder all use the same serial decoder. This control also avoids allocating the proposal head. Add `--idle-seconds 6` to any study to record equal-duration idle intervals immediately before loading and after warmup. Neither interval counts toward throughput.

New measurements include process page-ins and disk read deltas from Darwin's `proc_pid_rusage` alongside system counters. The resident size and physical footprint are process snapshots at interval boundaries. Active MLX allocation, peak MLX allocation and Metal's recommended working set describe different quantities. Peak process memory can exceed the two snapshots. All snapshots sit outside the timed decode interval. Background paging can interfere even if the model process reads nothing from storage. The same machine-level exclusion rules apply.

## Replay an exactness failure

```sh
./inkling divergence --input runs/traffic.jsonl --out runs/divergence.json
```

Use the raw local routing file. The diagnostic verifies the source sequence hashes, device key and prompt, then reproduces each first mismatch. It requires a differing token after prefill. It checks the recovered serial and speculative decisions before exporting a four-way comparison of cache history and verification shape. Each cell records signed logit margins, hidden-state RMS differences at 49 taps and the visits with changed expert sets. Indices start at zero. The export contains no generated text or token IDs. This is a correctness diagnostic only.

For short FP16 histories the [cache probe](../src/inkbench/cache_probe.py) also swaps KV and short convolution state independently. The optional origin check needs a fully accepted linear first block of width 2–8 and a subsequent round. It reads the first layer's intermediates on the diagnostic thread with a temporary Python profile callback specific to the pinned source. When the second block is partially accepted and linear, it validates the active KV and convolution data after rollback. A missing origin or rollback record means the case was inapplicable. No hooks are installed in benchmark processes.

## Interruptions and timing integrity

New samples compare the difference between wall-clock and monotonic elapsed times. A discrepancy over one second in either direction flags the trial as `clock_gap`. The study exporter also checks total wall time against time to first token plus synchronized decode time, including for earlier raw studies. It adds `wall_gap` and disqualifies an otherwise eligible trial if more than one second is unexplained. A discrepancy can reflect suspension, clock adjustment or unusual delays outside the timed section. Treat it as a reason to exclude the timing, without inferring a specific cause. The exporter checks the expected A/A, screen and long replay schedules and recomputes the recorded host flags.

## Repeat the longer plugged-in screen

```sh
./inkling study --idle-seconds 6 --tokens 128 --reps 2 --aa-pairs 3 --long-reps 1 --long-modes serial linear2 linear3 linear4 linear6 linear8 upstream --context 128 512 2048 4096 --out runs/ac-default.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.results screen runs/ac-default.jsonl
```

The 128-token cap applies to generated tokens in the development screen. The `--context` values are input lengths for the separate fit probes. Use the AC study to reproduce [the longer parity table](results.md#longer-answers-on-ac-power). Keep other power conditions separate.

## Recompute the timing analysis without a model

From the repository root use Python with NumPy. The public round table contains aggregate work counts and milliseconds. Recomputing the results needs neither Metal nor weights.

```sh
PYTHONPATH=src python3 -m inkbench.round_cost evidence/m5/rounds.csv
```

To build a new table, run the two independent diagnostics above on the same prompt and settings. The join expects one unsplit timing trace per mode. It refuses a changed output hash or yield sequence.

```sh
PYTHONPATH=src .venv/bin/python -m inkbench.round_cost runs/rounds.csv --join runs/traffic.jsonl runs/timeline.jsonl
```

The corresponding AC specialist check used a single pass per mode to test reproducibility of the first token differences across drafters.

```sh
./inkling study --drafter specialist --idle-seconds 6 --tokens 128 --reps 1 --aa-pairs 0 --long-reps 1 --long-modes serial linear2 linear3 linear4 linear6 linear8 upstream --context 128 512 2048 4096 --out runs/ac-specialist.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.results screen runs/ac-specialist.jsonl
```

## Test whether the timing model transfers

Train one set of coefficients for linear 4 and another for upstream using only the published terminal replay. Keep those coefficients fixed when scoring code, reasoning and prose. For each prompt use the first original development task and a cap of 128 tokens. Run a single diagnostic timing pass and a separate routing pass per mode. Alternate mode order by prompt. Keep machine warnings and all observations.

```sh
scripts/timeline.sh
./inkling transfer --out runs/transfer.jsonl
./inkling transfer --input runs/transfer.jsonl
```

The timing pass records the widths and tree flags via Python array dimensions without forcing tensor values to the CPU. The routing pass reads the actual expert assignments. Check that calls, contexts, yield sizes, hashes and shapes agree. Scoring also checks both earlier AC screen repetitions for the matching output hash. The primary metric is mean absolute error in milliseconds, pooled over all rounds whose kind and width occur in the training trace. Report the number of unseen shapes excluded, plus errors for each prompt. Do not adjust for thermal state, fit a new intercept to each prompt or drop slow rounds. A transfer result tests an explanation of measured latency using routing known after the fact. Building a scheduling policy requires a separate test with information available before the verification.

Recalculate the [transfer scores](results.md#does-it-transfer-to-other-prompts) from the published counts and latencies without loading the model.

```sh
./inkling transfer --input evidence/m5/transfer.jsonl
```

## Recheck effective copy bandwidth

Run the copy kernel in three new processes using the same pinned MLX as inference. Record the median of the three per-process medians at each size. The 256 MiB measurement is the sensitivity check for the [model traffic calculation](results.md#how-much-more-can-expert-reuse-save).

```sh
mkdir -p runs
for i in 1 2 3; do ./inkling bandwidth > "runs/bandwidth-$i.json"; done
```

Each process verifies the final buffer contents. Each trial times eight synchronized copy iterations, with 11 trials per size and three warmup copies. A trial counts both the logical read and write bytes.

## Isolate projection differences

```sh
./inkling projections --input runs/traffic.jsonl --out runs/projections.json
```

Use the original local routing capture with token IDs. The probe selects fully accepted first linear blocks with matching tokens and one example per width from two through eight. Starting from the same serial prompt cache it runs all eight combinations of native and single-row projections. Every selected operation must be intercepted at all 48 visits. The probe compares active state, 49 hidden snapshots, raw vocabulary logits and greedy decisions against one-token replay. All temporary substitutions are confined to the diagnostic command. The [measured controls](results.md#which-projections-contribute-to-the-difference) include no performance claims.

Five extra block controls test the output vocabulary head, the expert router and the message gates between passes. The router control changes the matrix product before expert selection, keeping the native top-eight kernel and planner. The message control uses two single-row gate operations on each of the 24 repeated visits. The full control records both native and single-row router and gate outputs on identical input activations. It saves counts for changed rows and operations only. The call counters count one intercepted block per operation, irrespective of how many rows it contains.

## Measure serial repeatability on AC

```sh
./inkling study --drafter none --idle-seconds 10 --tokens 64 --aa-pairs 9 --reps 2 --long-reps 3 --context 128 512 2048 4096 --out runs/ac-serial.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.results screen runs/ac-serial.jsonl > runs/ac-serial.json
PYTHONPATH=src .venv/bin/python -m inkbench.results stability runs/ac-serial.json
```

This fixed panel cycles through code, reasoning and prose three times. Within each A/A pair the two requests are consecutive and use the same prompt, configuration and output cap. Keep a pair only when both timings qualify and both outputs match the reference. Report the median and maximum of the faster rate divided by the slower rate minus one. The pooled descriptive rate sums tokens and seconds over both arms of eligible pairs. Nulls preserve missing measurements. These gaps describe short-term repeatability on the observed prompts. A comparison across machines, temperatures or longer responses requires separate measurements.

The `stability` command works on public study exports without weights. For example, run it on `evidence/m5/serial-only.json` to check that no complete battery pair qualified.

## Compare every committed score vector

```sh
./inkling parity --input runs/traffic.jsonl --out runs/parity.jsonl
```

Use the private trace from `./inkling traffic`. The parity diagnostic rebuilds a serial reference on the terminal prompt and checks its ordered vocabulary scores against every recorded serial decision. It runs each original greedy stream with native arithmetic and with temporary one-row controls, leaving prompt processing, proposal generation, top-eight selection, acceptance and cache commit logic in place. It validates the native output hash against the routing capture.

For each yield the diagnostic reads the target's raw, pre-softcap scores and the actual committed node indices, including noncontiguous tree paths. It checks the winning token for each row. It compares SHA-256 fingerprints of contiguous row bytes, dtype and size against serial from the second token up to and including the first different decision. Equal fingerprints include the sign of zero. The first token comes from prefill and is checked separately. The output file contains aggregate counts and hashes. The device synchronizations, repeated projections and hashing make these runs unsuitable for timing.

The third stream adds one-row attention. Each query sees the previous cache and only its causal ancestors. For noncontiguous tree paths the diagnostic gathers keys and values into ancestor order before calling upstream attention. It rejects unsupported layouts and windows beyond 1,024 positions. The two earlier streams keep the usual batched attention. The six projection substitutions cover the attention inputs, attention output, experts, routing scores, message gates and vocabulary head. Keep this command separate from benchmarks. The diagnostic commands leave ordinary inference unchanged.
