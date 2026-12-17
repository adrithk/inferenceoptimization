# Experiment protocol

Run one inference process at a time. Keep the power source stable and record the thermal state. Use an unused output path for each experiment. The local JSONL files can contain complete output token sequences and prompts.

Use `--require-ac` with `benchmark`, `soak`, `study` or an `overhead` capture for plugged-in measurements. This checks the power source before loading weights and at request boundaries. During a cooldown it checks at most 15 seconds apart. If the power header claims AC while the internal battery reports discharging, the source is unconfirmed. An interrupted run keeps the data already written. The flag does not change any macOS settings.

Exact-mode trials carry a SHA-256 fingerprint of the local verifier source. Study, context and soak exports preserve it, and paired comparisons and development rankings reject missing or mixed fingerprints. Use a fresh output file after changing the verifier. The fingerprint identifies the implementation, while prompt, token and score hashes check what it processed and produced.

## 1. Find a clean operating range

Run `scripts/first_light.sh` first. This loads one model for the six decoder variants, logit replay, forced rollback cases and route capture. The pilot uses 32-token prefill chunks to reduce temporary memory. Use `--chunk 32` to fix this setting across comparisons. An experiment containing an [exact verifier](exact.md) defaults to 32 for every participant. An ordinary serial-only benchmark defaults to 256. Read [memory and parity findings](memory.md) before interpreting results.

Feasibility, benchmark and soak store the initial eight-token serial pass in a separate `.startup.jsonl` file. This isolates initial residency and compilation from the measured rows. The ordinary per-mode warmups and reference checks still apply. A measured run fails for any increase in swap usage, swapouts or pageouts, over 1,024 swapins, a power source change or a critical thermal state. Telemetry is system-wide.


```sh
./inkling feasibility --context 128 512 2048 4096 --out runs/fit.jsonl
./inkling verify
./inkling benchmark --suite aa --context 512 --out runs/aa.jsonl
./inkling compare --input runs/aa.jsonl --base A --candidate B
```

The serial reference uses greedy decoding, independent FP16 KV state, all loops, all eight routed experts and a full vocabulary. Record the first mismatch even for a near tie. An exact result means identical token IDs through EOS or the cap on the tested prompts. It is not a proof of floating-point invariance.

A/A runs use two labels for the same implementation. Use the empirical noise level to set repetitions before testing a finalist. The short A/A suite is a pilot. Its three prompts do not support a population-wide precision claim.

Use the [context ladder and soak](limits.md) for limits and sustained speed. The ladder retries a length whose flags are only system-wide and stops when every attempt pages the model or grows swap. The soak records every request through a 20-minute window after a ten-minute cooldown.

```sh
./inkling limits --drafter none --mode serial --out runs/ladder.jsonl
./inkling soak --require-ac --drafter none --mode serial --context 0 --out runs/soak.jsonl
./inkling overhead --require-ac --grouped --out runs/overhead-ac.jsonl
```

## 2. Tune on development prompts only

```sh
./inkling benchmark --suite sweep --context 512 --out runs/default.jsonl
./inkling benchmark --suite sweep --drafter specialist --context 512 --out runs/specialist.jsonl
./inkling autotune --input runs/default.jsonl runs/specialist.jsonl
./inkling calibrate --context 512 2048 --out runs/costs.json
./inkling benchmark --suite dev --modes upstream calibrated adaptive --context 512 2048 --profile runs/costs.json --out runs/dev.jsonl
./inkling compare --base upstream --candidate adaptive --input runs/dev.jsonl
```

The sweep compares serial, upstream EAGLE-2 and fixed linear blocks. Width includes the anchor. Calibration uses median full-round time per shape and context bucket with at least three samples. Unmeasured shapes use scaled upstream costs. The adaptive variant also skips drafting for four steps after three unsuccessful proposals. Selection changes only the work the target verifies. The unmodified target still chooses tokens. The runtime patch is in memory and guarded by a source checksum.

## 3. Diagnose outside timed trials

```sh
./inkling profile --mode upstream --context 512 --routes --out runs/routes.jsonl
./inkling probes --tokens 8 --reps 3 --context 128 --out runs/probes.jsonl
./inkling replay --tokens 8 --input runs/probes.jsonl
./inkling bandwidth
./inkling groups
./inkling packed --reps 21 > runs/packed.json
./inkling shortlist > runs/shortlist.json
```

Routing captures include rejected positions. The traffic proxy counts packed projections per four-route work unit and estimates one attention-cache scan per visit. It excludes some activations, drafting, cache effects and host overhead. It is not a measurement of DRAM bytes. Run Metal System Trace separately with full Xcode to identify CPU gaps, dispatches and GPU work.

The oracle reconstructs a serial prefix with drafter taps before each candidate, disables suffix copy and tests caps 1, 3, 4, 8 and 16. Each cap permits the inner scheduler to choose a smaller tree. Replay minimizes total observed transition cost across matching prefixes. This is conditional on canonical reconstruction and interchangeable post-commit states. Validate any selected policy in fresh live runs. Set the replay horizon to the recorded horizon if the reference stops early.

## 4. Validate a frozen candidate

```sh
./inkling benchmark --suite held --modes upstream adaptive --profile runs/costs.json --out runs/held.jsonl
./inkling compare --input runs/held.jsonl --base upstream --candidate adaptive
./inkling soak --mode upstream --context 512 --out runs/sustained-upstream.jsonl
./inkling soak --mode adaptive --context 512 --profile runs/costs.json --out runs/sustained-adaptive.jsonl
```

Use the best passing development baseline for each category. The example assumes upstream wins. The held-out suite uses 36 original prompts across code, reasoning and prose with a deterministic archive-log distractor to reach the requested context. Default lengths are 512, 2048 and 4096 with up to 256 generated tokens and five paired trials. Restrict to mutually feasible lengths. Keep file copying separate. Each soak begins after a ten-minute cooldown and nominal thermal state, then repeats a single prompt for 20 minutes.

The primary statistic averages paired log speed ratios over repetitions and contexts within each prompt, then prompts within domain and equally across domains. The 95% interval resamples whole prompts within each domain. Also report total tokens divided by total time. Comparisons reject invalid, diagnostic, duplicate, mismatched or unpaired rows. TTFT includes the first generated token. Timed throughput excludes that token, model loading, warmup and display overhead.

## 5. Demonstrate output parity

```sh
./inkling generate --mode serial --out runs/base.jsonl
./inkling demo --input runs/base.jsonl runs/candidate.jsonl
# In another terminal, with the identical prompt and token cap
./inkling generate --mode upstream --out runs/candidate.jsonl
```

Open the printed loopback URL. Both files can also be replayed after capture. The demo reads incremental events and compares raw IDs. Avoid using interactive timings for performance claims.
