# Context limits, sustained runs and batch-invariant kernels

December 16, 2026 · 8-core M5 · 16 GB · AC power · serial decoder without a drafter · 32-token prefill chunks

This page covers the Phase 1 context ladder, which is still in progress, and the tools added for the sustained soak, the multi-prompt parity check, correction costs and batch-invariant kernels. **Only the ladder has been run so far.** Other sections describe code that is implemented and unit tested but has no model results yet.

## How far can the exact baseline go without paging?

**Contexts up to 4,096 tokens fit with no model paging or swap growth. Only 512 and 2,048 passed the strict timing gate.** Decode speed fell from 22.15 to 21.1 tokens/s across this range, and time to the first token grew linearly at about 97 prompt tokens/s.

| Context | Attempts | Strict-clean | Fit | Time to first token | Decode tok/s, all attempts | Peak MLX memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 1 | 1 | 5.2 s | 22.15 | 9,228 MB |
| 1,024 | 3 | 0 | 3 | 10.5 s | 21.63 | 9,398 MB |
| 2,048 | 3 | 1 | 3 | 21.0 s | 21.47 | 9,552 MB |
| 4,096 | 3 | 0 | 3 | 43.3 s | 20.46 | 9,663 MB |

[Public export](../evidence/m5/ladder.json). Each attempt used the first development coding prompt padded with the deterministic archive log, 64 generated tokens and a 10-second idle sample beforehand. Every repeated attempt reproduced the same output hash. The third 4,096 attempt decoded at 19.24 tok/s against 21.1 for the first two, so the pooled rate in the table is lower than either typical attempt. The ladder process was still running at 8,192 and 16,384 when this page was written. Rerun the export when it finishes.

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

## Batch-invariant kernels (implemented, not validated)

Reading the pinned runtime shows why verification arithmetic differs from serial decoding on this M5:

| Operation | One token | Block of 2–8 tokens |
| --- | --- | --- |
| Expert gate/up and down | Direct evolved kernel, one threadgroup per slot, 16 lanes for width 2,304, per-token `dot` sums | Grouped kernel, half-precision FMA partial sums, 8 lanes |
| SwiGLU and rotation | Evolved kernel in a three-part configuration | One-part configuration |
| Attention and output projections | Evolved `dot` kernel, 16 lanes, one FMA chain per token and row | An older dense kernel |
| Vocabulary head | Evolved `dot` kernel, 8 lanes, four rows per thread | Transposed 8×8 SIMD-group kernel |

The new [invariant module](../src/inkbench/invariant.py) runs each block through the single-token configuration in **one dispatch per kernel**. For experts it launches the direct kernel over all 8·T slots, so each slot executes the same code it would execute alone. For dense projections and the head it widens the evolved `dot` kernel to T accumulators while keeping its lanes, rows per thread and reduction. Each token keeps its own FMA chain, and every weight chunk is decoded once per block rather than once per token. The router uses batched matrix-vector products.

These are hypotheses until the bits match. The checks are, in order:

1. `./inkling invariant` compares gate/up, SwiGLU and down on four real packed layers at widths 2–8, with and without shared experts, against one-row calls. It also times native, one-row and one-dispatch versions.
2. The parity suite above checks the new controls on full streams.
3. The overhead run measures what they cost.

Message gates and attention still run one row at a time. Attention is the hardest case, because each query in a block has a different length and, in a tree, a gathered ancestor path.

The expert kernel launched over every slot still reads each expert's weights once per assignment. A grouped variant that keeps the single-token per-row arithmetic and shares weight decoding across tokens routed to the same expert is the next kernel to write, if the bit checks pass.
