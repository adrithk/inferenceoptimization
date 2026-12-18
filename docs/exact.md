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

## Batched one-row products

For a verification block of width T, ordinary matrix multiplication can change the reduction that computes a router score. To preserve the single-token calculation, the [verifier](../src/inkbench/exact.py) puts T in a batch dimension. Each product has shape `[1,K] @ [K,N]`. A singleton dimension on the weights lets MLX share them across tokens. The same function covers the MLP gate and all three QKV gates, including the case where they share a hidden state. The implementation replaces a Python loop and a concatenation with one batched expression for each product.

The [M5 check](../evidence/m5/matvec.json) compared every width from 2 through 32 on the actual 24 router matrices and all 12 sets of message gates. It tested the shared and separate QKV inputs independently. With synthetic activations, **205,605,888 of 205,605,888 FP16 and BF16 outputs matched bit for bit**. This checks the pinned MLX backend. A different release could select different kernels.

| Operation on layer 10 | Width 4, row loop → batch | Width 8, row loop → batch |
| --- | ---: | ---: |
| Router | 38.28 → 28.55 µs | 48.43 → 34.46 µs |
| MLP gate | 114.92 → 48.53 µs | 199.78 → 57.35 µs |
| QKV gates with shared hidden state | 133.54 → 71.98 µs | 239.73 → 103.58 µs |
| QKV gates with separate hidden states | 113.97 → 85.31 µs | 212.85 → 124.58 µs |

The medians include graph construction, evaluation and a final synchronization amortized across eight calls. Each shape was warmed and measured in 11 randomized pairs. The isolated runs reuse weights. Repeating these savings across 48 visits would overstate what the timings establish about model speed. Thermal state stayed nominal on battery. The session recorded 254 system pageouts.

The [integrated replay](../evidence/m5/regression-matvec.jsonl) matched the serial hashes for all six 256-token streams and their 1,530 complete score vectors. Fixed linear decoding and adaptive decoding retained the same width counts and accepted path statistics. All six streams recorded pageouts.

Reproduce both checks with local assets. The second command reuses the serial fingerprints in `parity-engine.jsonl` and refuses a device or prompt mismatch. It makes one instrumented pass per stream. A fresh `./inkling parity` run also checks uninstrumented output and pinpoints the first difference.

```sh
export PYTHONPATH=src:.local/upstream HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m inkbench.matvec_probe > runs/matvec.json
.venv/bin/python -m inkbench.regression --out runs/regression.jsonl
```

## Tiled dense projections

In the earlier exact verifier, some attention projections [split verification blocks into pairs](limits.md#batch-invariant-kernels). The original Metal kernel held four expanded input vectors per token alongside its accumulators. Widening the block made it slower. Pairing kept the working set small but repeated weight decoding and launched multiple kernels.

The [new kernel](../src/inkbench/dense.py) unpacks 16 weights and consumes the inputs of one token at a time. It keeps one four-component FP32 accumulator per position. A group of 16 lanes owns a single output row. The fused multiply-add sequence, component sum, lane shuffles and final scale preserve the serial order. Widths three and four use four positions per tile. Larger widths use eight. Extra planes in the grid handle additional tiles in the same dispatch. The last tile repeats its final legal input for unused positions and writes only real results.

The change applies to 21 output stages and five QKV stages. The other 22 stages use a different lookup table layout. Those, the vocabulary head, and blocks of width one and two keep the previous path.

### Results on all applicable stages

The [projection test](../evidence/m5/dense-tile.json) reads the actual packed linears with synthetic rotated inputs. It checked **780 combinations** of stage and width, from 3 through 32. Both the previous and new kernels matched **47,913,600 FP32 outputs** from independent single-position calls.

| Verification width | Median speedup across 26 stages | Smallest | Largest |
| ---: | ---: | ---: | ---: |
| 3 | 1.54× | 1.20× | 1.86× |
| 4 | 1.55× | 1.35× | 1.80× |
| 8 | 2.08× | 1.41× | 2.82× |
| 16 | 2.17× | 1.12× | 2.50× |
| 32 | 2.20× | 1.01× | 2.68× |

For each stage, divide the median pair-split time by the median tiled time across nine randomized pairs. Each sample includes graph construction, five queued calls and a final synchronization. The table gives each physical stage equal weight. These isolated calls reuse buffers and omit all other model work. The Air ran on battery at nominal thermal state and logged 1,347 system swap-ins. Small differences may be noise.

The [combined replay](../evidence/m5/regression-dense.jsonl) exercised tiled projections, batched routing and message gates, grouped experts and the attention grid together. All six streams reproduced the reference hashes for the full responses and 1,530 score rows. The same 45 branched blocks and 26 noncontiguous winning paths occurred. Each replay recorded pageouts. The experiment establishes development parity and leaves sustained throughput unmeasured.

```sh
PYTHONPATH=src:.local/upstream .venv/bin/python -m inkbench.dense_probe > runs/dense-tile.json
```

## Wide direct-L1 periodic experts and `exact-m5`

Subsequent profiling on the 8-core M5 Air identified four additional exact-verifier bottlenecks and led to the M5-calibrated decoder [`exact-m5`](m5_decode.md):

- **Contiguous `sg8` dense inputs (`T=5..8`):** [`_stage.sg8`](../src/inkbench/exact.py) now consumes `[n_mats * T, n]` directly and skips `transpose_for_sg8=True`, removing 48 transpose+copy round-trips per verification block.
- **`lut_rows` `T>8` tiling:** [`invariant.lut_rows`](../src/inkbench/invariant.py) chunks widths above 8 into 8-token tiles, eliminating register spilling (`T=16` dropped from `140.75 ms → 32.12 ms`, 4.4× faster).
- **Unrolled `c1..c8` periodic MoE with direct-L1 `scalar_luts`:** [`invariant._grouped_wide_kernel`](../src/inkbench/invariant.py) groups up to 8 slots per expert work unit at `T >= 5` using pure scalar accumulators and reads `scalar_luts` directly from device L1 instead of staging an 8 KiB `threadgroup half tg_lut[4096]` copy + barrier per threadgroup (`-0.20` to `-1.69 ms` across `T=2..8` on top of `-4.3` to `-10.8 ms` from `c8`).
- **Bit-exact parity on the updated revision:** Fresh parity checks matched **0 / 2,295** unequal 200,058-vocab raw score rows at `ctx=0` across `exact-m5`, `exact-upstream`, and `exact-linear4` ([exact-m5-parity.jsonl](../evidence/m5/exact-m5-parity.jsonl)), plus **0 / 126** unequal score rows at `ctx=1280` across the sliding-window and split-K boundary ([exact-m5-parity-1280.jsonl](../evidence/m5/exact-m5-parity-1280.jsonl)). See [docs/m5_decode.md](m5_decode.md) for the held-out and 20-minute AC soak results.
