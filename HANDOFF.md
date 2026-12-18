# Inkbench continuation guide

Updated 17 December 2026, Pacific time. The last tested code before this guide is [de03893](https://github.com/adrithk/inferenceoptimization/commit/de03893). Use the current `main` checkout. The [previous handoff](https://github.com/adrithk/inferenceoptimization/blob/b023f95/HANDOFF.md) documents the original diagnostic work.

## Start here

The goal is **25% higher sustained single-stream decode throughput** than the strongest compatible baseline for Inkling 2 Mini, LookAtMyQuant 8.9 GB, on the 8-core M5 MacBook Air with 16 GB. Preserve greedy output, the packed weights, 32-token prefill chunks and the FP16 KV cache. The optimized verifier is integrated. **A sustained end-to-end win is still unproven.**

**Current AC capture.** A new serial soak started with external power at 16:40 Pacific on 17 December. At this checkpoint the load and reference rows were written and the ten-minute cooldown had begun. The load recorded swap growth and pageouts. The planned timed window is 1,200 seconds. Check the process and log before loading any model. A quiet log during cooldown is normal.

```sh
git status --short --branch
git log -4 --oneline
pmset -g batt
pgrep -fl 'inkbench.cli|inkbench.regression'
tail -5 .local/dec17-soak2.log
wc -l runs/dec17/soak-ac2.jsonl
```

Only one inference process fits comfortably. If the soak is running, let it finish. If the file ends at load, reference or cooldown and the process is gone, it contains no timed requests. Keep interrupted files and use fresh output paths for new captures. Local files under `runs/` and `.local/` are intentionally ignored. On a different checkout follow the [README](README.md) to restore the pinned environment.

## What works

- The [private verifier](src/inkbench/exact.py) shares packed weights with serial decoding. `exact-linear4` verifies an anchor plus three proposals. `exact-upstream` preserves the upstream EAGLE-2 tree and suffix-copy decisions. Prompt processing and single-token calls retain the serial implementation. Native `linear4` and `upstream` can diverge. The old diagnostic `ROTATED` substitutions do not measure the integrated decoder.
- [Combined regression](evidence/m5/regression-dense.jsonl) against the [serial fingerprints](evidence/m5/parity-engine.jsonl) matched all six 256-token streams and all 1,530 post-prefill score vectors. Code, reasoning and prose exercised 45 branched blocks and 26 winning paths that skipped siblings. All had paging flags. Verifier fingerprint `7d5f20d1d220b8172cbf929b599613b5c051006fe6223c5e1e7486ac597cd74c`. The [1,280-token check](evidence/m5/parity-engine-1280.jsonl) predates the latest kernels.
- [Exact kernel evidence](docs/exact.md) covers grouped expert arithmetic, attention without prefix copies, batched one-row router and message products and Metal projection tiles. At width four the 26 applicable projections reached 1.55× median isolated speedup. One eight-position tree with 4,096 cached keys went from 3.74 to 1.29 ms. These component timings cannot be added together to estimate tokens/s.
- [Scheduling](docs/scheduling.md) has already been investigated. An offline oracle projected 22.2% over the best fixed or capped policy per prompt. The strongest of four practical variants projected +2.2% overall and −2.6% on code. It missed the predeclared 5% and no-regression threshold. Real future routing and acceptance are unavailable to a live policy. Keep this work diagnostic.
- [20.88 tok/s](docs/results.md) came from three short, resident serial runs on one prompt. The [earlier battery soak](docs/limits.md) stopped at 759 of 1,200 seconds with only two clean requests. Neither rate establishes the sustained AC target. The held-out suite remains unused.

## Next measurements, in order

1. **Check the AC serial result.** Export after the process exits. Inspect `completed_window`, exact and clean request counts, thermal windows, host flags, model page-ins and swap growth. Preserve an incomplete result as diagnostic. If a fresh capture is needed, use the command below with a new name. Check for actual AC power first. A discharging battery invalidates a stale AC header.

```sh
PYTHONPATH=src .venv/bin/python -m inkbench.limits soak runs/dec17/soak-ac2.jsonl
# Fresh capture only if needed
./inkling soak --require-ac --drafter none --mode serial --chunk 32 --context 0 --tokens 256 --cooldown 600 --seconds 1200 --out runs/serial-ac-new.jsonl
```

2. **Measure the integrated modes on development prompts.** Use the pinned default drafter in one resident process. Keep uninstrumented throughput separate from route, score and GPU traces. Check exactness and eligibility for each prompt before interpreting the pooled rate. The screen retains flagged attempts for diagnosis.

```sh
./inkling study --require-ac --modes serial exact-linear4 exact-upstream --chunk 32 --tokens 256 --reps 2 --aa-pairs 3 --long-reps 0 --idle-seconds 6 --out runs/exact-screen-new.jsonl
PYTHONPATH=src .venv/bin/python -m inkbench.results screen runs/exact-screen-new.jsonl
```

3. **Close the coverage gap.** Rerun fresh parity at the sliding-cache boundary on the current revision. On short prompts the fast regression compares score hashes in one instrumented pass. Use fresh parity to identify a first mismatch or after a runtime change.

```sh
./inkling parity --suite dev --modes exact-linear4 exact-upstream --limit 1 --context 1280 --tokens 64 --out runs/exact-long-new.jsonl
PYTHONPATH=src:.local/upstream HF_HUB_OFFLINE=1 .venv/bin/python -m inkbench.regression --out runs/regression-new.jsonl
```

4. **Follow the measurements.** If paging dominates, characterize idle versus model pressure before spending more GPU time. Never relax the published timing gates. If a mode wins, test it against the best passing competitor for each workload on mutually feasible contexts. Validate with paired repetitions and matched cold starts, then matched AC soaks. A held-out release requires a frozen choice and the [benchmark protocol](docs/experiments.md). If there is no win, profile the actual exact path first and prioritize round cost and committed tokens per round.

## Quick checks and publishing

```sh
INK_METAL_TEST=1 scripts/test.sh
./inkling chat --mode exact-upstream --tokens 512
open evidence/index.html
```

The last full suite passed 122 tests with Metal. The offline report includes 169 kernel comparisons and 381 scheduling decisions. Rebuild it with `PYTHONPATH=src .venv/bin/python -m inkbench.demo` after changing its inputs. Test on the actual Mac outside a restricted shell if Metal or host telemetry is unavailable.

Keep changes small, tested, documented and pushed to public `main`. Publish sanitized measurement exports only after inspection. Keep weights, prompts, token IDs, raw logs and per-token routing private. Avoid changing macOS settings or closing other applications. Record limitations and negative findings alongside any improvements.
