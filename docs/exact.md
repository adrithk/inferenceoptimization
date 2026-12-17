# Greedy verification on the M5

The serial target decides every generated token. A drafter proposes several continuations so the target can check them together. A faster block is useful only if it advances the response enough to repay the cost of proposing and checking discarded tokens.

```sh
./inkling generate --mode exact-upstream --tokens 512 --prompt "Explain how black holes work."
./inkling chat --mode exact-linear4 --tokens 512
```

`exact-linear4` checks the current token plus three proposals. `exact-upstream` keeps LookAtMyQuant's adaptive EAGLE-2 tree, linear and suffix-copy decisions. Both use the pinned 8.9 GB packed weights, a tiled DSpark head, 32-token prefill chunks by default and the independent FP16 attention caches. The `exact-` prefix selects a verification implementation. Every new workload still needs a serial comparison.

## What changed

The [numerical investigation](limits.md#batch-invariant-kernels) found that native verification can change the ranking of close tokens. A different projection tiling can perturb the cache even when the next token agrees. The original experiment replaced operations temporarily inside a diagnostic.

The [engine](../src/inkbench/engine.py) now constructs a [private verifier](../src/inkbench/exact.py) on first use. It shares the packed arrays with the reference. Prompt processing and single-row decoding retain the original operations. A multi-row verification block uses the following changes.

- The router uses one-row products and passes both work plans from the fused top-eight selection directly to the [grouped expert kernels](../src/inkbench/invariant.py). Each work unit can serve up to four assignments. NVFP4 dot products use the serial precision and reduction order.
- Dense stages and the head preserve the single-token arithmetic. Wider QKV rotations are split before the kernel would switch at 64 transformed rows.
- Message gates and attention keep serial row order. When a tree path skips a sibling, its attention sees the prefix and its own ancestors in order. This also keeps the positions correct when the sliding cache has discarded old keys.

The verifier does not patch MLX or the model classes. The upstream loader, drafter, acceptance rules and cache commits are shared. Diagnostic hooks apply only to separate replays.

## What matched

In the [development run](../evidence/m5/parity-engine.jsonl), each mode generated a normal response first. A second pass captured the raw scores of every committed position and checked the winner against the emitted token. The reference hashes also match the [earlier serial runs](../evidence/m5/parity-dev-rotated.jsonl).

| Prompt | Prompt tokens | Linear rounds | Adaptive rounds | Adaptive trees | Winning paths that skipped a sibling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 41 | 107 | 104 | 17 | 10 |
| Reasoning | 61 | 97 | 85 | 13 | 9 |
| Prose | 39 | 139 | 141 | 15 | 7 |

All six responses matched all 256 serial token IDs. The first token comes from prefill. The next 255 positions per response matched byte for byte across 200,058 scores each. The reasoning stream exercised widths 16 and 32. These are three development prompts with the default drafter. System paging affected this battery session and the diagnostics collect scores on the CPU, so these rows contribute no timing claims.

In a [separate 1,280-token test](../evidence/m5/parity-engine-1280.jsonl), the code prompt was padded through the sliding cache's compaction boundary. Both implementations reproduced 64 tokens and all 63 decode score rows. The adaptive run reached width 16 but used no branched blocks. A branch with a nonzero cache start is covered separately in the [unit tests](../tests/test_exact.py). The long-prompt session had paging and swap growth.

## Reproduce

Use fresh output paths. The parity file contains counts and fingerprints. Benchmark logs contain token IDs and should stay local.

```sh
./inkling parity --suite dev --modes exact-linear4 exact-upstream --out runs/parity-engine.jsonl
./inkling parity --suite dev --modes exact-linear4 exact-upstream --limit 1 --context 1280 --tokens 64 --out runs/parity-1280.jsonl
./inkling benchmark --suite smoke --modes serial exact-upstream --context 512 --tokens 64 --out runs/exact-smoke.jsonl
```

For additional checks, `parity --suite dev` takes `--limit` for the first 1–9 development prompts and `--context` for a single padded prompt length. The ordinary benchmark warms each mode, checks serial IDs and applies the same [timing gates](experiments.md) to both. Sessions with an exact mode include a local implementation fingerprint, so editing the verifier invalidates a partial benchmark.

## Attention without prefix copies

When a tree proposes two replies, a token on the second branch must ignore the first branch's keys. Masking the sibling can still change which SIMD lane sums the next key. The original exact path recovered serial order by gathering each noncontiguous path and concatenating it to the history. For an eight-node binary tree with six such paths and 4,096 cached keys, that operation logically copies **96 MiB of prior keys and values per layer visit**. This counts the size of the copied tensors. Physical memory traffic depends on caching and the backend.

The [Metal implementation](../src/inkbench/attention.py) builds a small ancestor table once per verification block. Each row contains the query depth and the offsets of its ancestors in the appended block. The kernel iterates over logical positions exactly as a serial query would. It translates only the suffix addresses when loading keys and values. Each query still has its own causal end, relative positions, split boundaries and reduction order.

- Short chains use the pinned non-tree kernel directly. Short trees change the two memory addresses and the query position.
- For longer contexts, an extra Metal grid dimension runs independent copies of the one-query split-K kernel. They write to the ordinary batched merge layout.
- A block straddling a change in split count falls back to individual rows. Nondefault fused-attention settings also keep the previous path.

### Isolated measurements

The [first kernel test](../evidence/m5/attention-grid.json) compared synthetic inputs for 21 combinations of shape, cache length and sliding position. All 534,528 FP32 output values matched bit for bit, including two dispatch-boundary cases that use the fallback. Each reported time is the median of 11 randomized measurements, each evaluating six queued calls and waiting for completion. Input creation and graph construction are excluded. The test ran on battery at nominal thermal state, with three system pageouts. The measurements describe isolated operations and do not establish an end-to-end speedup.

The [integrated rerun](../evidence/m5/parity-grid.jsonl) on the same three development prompts preserved all six responses and 1,530 score rows. The widths, round counts, 45 branched verifications and 26 winning paths that skipped siblings also matched the previous verifier. The replay retained its paging flags.

| Prior tokens | Shape | Per-row calls | Shared grid | Prior KV copies avoided |
| ---: | --- | ---: | ---: | ---: |
| 128 | Linear 4 | 76.4 µs | 53.7 µs | 0 |
| 128 | Tree 8 | 138.7 µs | 81.7 µs | 3 MiB |
| 1,024 with a shifted window | Tree 8 | 809.5 µs | 525.2 µs | 24 MiB |
| 4,096 | Linear 4 | 751.3 µs | 698.6 µs | 0 |
| 4,096 | Tree 8 | 3,735.5 µs | 1,290.0 µs | 96 MiB |
| 8,192 | Tree 8 | 6,358.1 µs | 2,523.7 µs | 192 MiB |

Reproduce the [attention test](../src/inkbench/attention_probe.py) on Metal without loading the model weights.

```sh
PYTHONPATH=src:.local/upstream .venv/bin/python -m inkbench.attention_probe
```
