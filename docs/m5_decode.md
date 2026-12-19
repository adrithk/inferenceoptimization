# `exact-m5`: Exact speculative decoding on the 8-core M5 Air

`exact-m5` delivers **+25.57% geometric mean (+25.00% pooled)** single-stream decode throughput across all 36 held-out prompts (180 paired trials, 360 runs, 100% identical greedy output to `serial`) on a fanless 16 GB Apple M5 MacBook Air while preserving the pinned 8.9 GB packed weights, 32-token prefill chunks, and independent FP16 KV caches.

```sh
./inkling generate --mode exact-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
./inkling chat --mode exact-m5 --tokens 512
```

---

## 1. Hardware ceiling on the 8-core M5 GPU

Op-level Metal timeline attribution (`T=2, 4, 8`) shows that periodic MoE projections (`gate_up` 45.5%, `down` 23.3%) consume **68.8% of total GPU time**, followed by dense attention projections (`13.6%`), non-MoE layer ops (`9.6%`), LM head (`3.8%`), and drafting (`2.1%–2.6%`).

Controlled micro-ablations on Layer 0 `gu` (`T=8`, 44.78 MB active packed weights) established the exact silicon bottleneck:

| Micro-ablation (`Layer 0 gu, T=8`) | Median ms | Effective weight bandwidth | Conclusion |
| --- | ---: | ---: | --- |
| DRAM stream only (no decode) | 0.398 ms | 112.5 GB/s | Full M5 memory bandwidth |
| Bit extraction (no LUT lookups) | 0.499 ms | 89.7 GB/s | Bit unpacking is cheap |
| Threadgroup LUT lookups (no FMA) | 1.401 ms | 32.0 GB/s | **100% LSU scalar-load bound** |
| Direct L1 LUT lookups (no FMA) | 1.361 ms | 32.9 GB/s | Shares the same unified LSU pipe |
| Full grouped kernel (`c1..c4`) | 1.434 ms | 31.2 GB/s | ALU/FMA adds <3% over LUT reads |

On the 8-core base M5, periodic trellis decoding is bound by the unified load/store unit's random 12-bit `half` LUT issue rate (~126B lookups/sec across 8 GPU cores). That hardware law ruled out two plausible-looking kernel ideas:
- **Multi-weight pair LUTs (`g=2`, 64–256 KiB):** Thrashed the M5 L1 data cache and ran **2×–4× slower** (`0.22×–0.55×`).
- **Dual-pipe TG SRAM + device L1 split:** Measured **1.00×** because threadgroup SRAM and L1 data cache share the same LSU issue pipe.

---

## 2. Exact verifier upgrades

Within the exact packed-weight constraint, four verified fixes cut per-round verifier latency while preserving 100% bit-exact 200K-vocab raw score vectors:

1. **Eliminated `sg8` transpose-and-copy overhead (`T=5..8`)** ([exact.py](../src/inkbench/exact.py)): `_stage.sg8` reads contiguous `[n_mats * T, n]` directly and `Verification` skips `transpose_for_sg8=True`, removing 48 transpose+copy round-trips per verification block.
2. **Fixed `lut_rows` register spilling at `T>8`** ([invariant.py](../src/inkbench/invariant.py)): Chunking `lut_rows` into 8-token tiles eliminated severe register spilling at wide copy blocks (`T=16` dropped from `140.75 ms → 32.12 ms`, **4.4× faster**).
3. **Unrolled `c1..c8` wide periodic MoE + direct-L1 `scalar_luts`** ([invariant.py](../src/inkbench/invariant.py)):
   - For `T >= 5` (`ns > 32`), `_plan_c8_kernel` and `_grouped_wide_kernel` group up to 8 token slots per expert work unit with pure compile-time scalar accumulators (cutting the 4-route cliff: `1.29–1.32×` on `3/5` splits, `1.43–1.45×` on `8×8`, `-4.3 ms` at `T=8`, `-10.8 ms` at `T=16`), while keeping zero extra plan cost at `T <= 4` via the fused router plan.
   - Dropping the 8 KiB `threadgroup half tg_lut[4096]` staging buffer, copy loop, and non-NVFP4 `threadgroup_barrier()` in favor of direct-L1 `scalar_luts` saved another **−0.20 to −1.69 ms** across `T=2..8` in strictly mirror-interleaved full-model A/B tests.
4. **Early Layer-0 async flush** ([exact.py](../src/inkbench/exact.py)) and **pre-load cooldown in `soak()`** ([limits.py](../src/inkbench/limits.py)): Cooling down to `nominal` *before* loading the 9.2 GB weights eliminated the pre-request-0 eviction that had flagged all 84 requests in the earlier AC soak.

---

## 3. M5-Air pipelined speculative decoder (`exact-m5`)

Upstream's speculative decoder assumes M5 Max verification ratios (where `T=8` is ~1.5× `T=1`), builds an 8–16-node branching EAGLE-2 tree with `argpartition`, and scores a 32,768-row draft head (~5.5 ms/draft). On the 8-core M5 Air, `T=8` costs **2.82× `T=1`** (~131 ms vs 46.7 ms) because 128-expert routing scales unique expert count steeply with block width, making discarded speculative positions expensive (~12–16 ms each).

[m5_decode.py](../src/inkbench/m5_decode.py) replaces that with a decoder calibrated directly to the base 8-core M5 Air:
- **Compiled `B=1, k=1` linear chain (`@mx.compile`):** No branching forest or `argpartition`; `d=3/5/7` drafts run in **2.6 / 2.9 / 3.4 ms** with 1.5× lower CPU dispatch overhead and zero token difference.
- **16K frequency shortlist (`SHORTLIST_LIMIT = 16384`):** Cuts draft-head RAM in half (19 MB vs 38 MB) and beat both `24K` (`+1.5%`) and `32K` (`+4%`) end-to-end.
- **Conservative M5-Air verify cost curve (`CONF_SCALE = 0.95`):** Penalizes deep over-drafting at `T=5..8` where autoregressive step confidence compounds optimistically (`+3.0%` to `+4.2%` faster across all 3 domains than an unpenalized raw latency curve).
- **Exact suffix copy capped at `COPY_MAX_T = 16` (`min_ngram = 5`):** `T=32` copy blocks committed identical tokens on `reasoning-2` while losing `-3.7%` (`+377 ms`) from wasted tail positions.
- **Zero-copy GPU draft buffer + single-buffer async pipelining + no skip-cooldown:** Because the compiled 16K drafter costs only `2.6–3.4 ms`, skipping drafts on low-confidence spans lost `-3.1%` to `-6.4%` across `code` and `prose` by missing immediate recovery spans.

- **Zero-extra-draft `F3`/`F4` micro-forks (`v3_fork`):** Extracts the step-1 runner-up `(top2_tok, top2_prob)` directly from the already-computed step-1 shortlist logits (zero extra matmul) and promotes uncertain rounds to a 3-node (`(-1, 0, 0)`) or DFS 4-node (`(-1, 0, 1, 0)`) causal tree verified via `make_tree_spec` + `commit_tree_verify`. Beat linear-only `exact-m5` on 6/6 dev prompts (`+0.65%` geomean, 100% fork hit rate) and scored **+26.87% geomean** (`+39.73%` reasoning, `+25.71%` code, `+16.25%` prose) on quiet `dev[:9]` × 2 ([lamq_v3fork_and_adapter_dev9.json](../evidence/m5/lamq_v3fork_and_adapter_dev9.json)) with **0 / 765** 200K-vocab score mismatches.
- **Pluggable cost tables (`linear_short` / `linear_long`):** Allows [FastModel](fast_model.md) (`fast-m5`) to reuse the same compiled speculative engine with its own measured Phase 3 curve (`FAST_M5_LINEAR_SHORT`, `23.78–66.78 ms`; Phase 2 used `24.41–60.98 ms`).
- **`fast-m5`-only decoder extensions (Phase 3, `inkling2-fast-lm-v3`):** `stream(...)` accepts `dynamic_shortlist`, `enable_dual_tree`, `allow_d2` and `adaptive_curve`. `fast-m5` turns all four on:
  - a fixed-shape 12,288 + 512-row `Q4_gs128` `DynamicShortlist` with batched `ingest(..., min_batch=16)`;
  - `B=2` `compiled_dual_rollout` with the 10-shape `DUAL_TREE_SHAPES` catalog;
  - draft depths `2/3/4/5/7`;
  - `AdaptiveVerifyCost`, which tracks `nominal → fair` throttling and caps `effective_max_T()` at `5`.

  `exact-m5` passes `enable_dual_tree=False` and keeps the static 16K shortlist with linear + `F3`/`F4` micro-forks, which measured faster on LAMQ's static 16K head.
- **Negative findings confirmed on M5 Air:**
  - `specialist` drafter (`mtp_4bit_8p9gb_v2`) underperformed `default` (`mtp_4bit`) across all 3 domains (`2.65` vs `2.84` committed tok/round on matched 32K shortlists, and `2.13` vs `2.31` `ar_accept` on `32K` LAMQ traces; it also omits `shortlist_ids`, causing a `125K`-row head fallback unless sliced).
  - Full branching EAGLE-2 trees (`br > 0`) and zero-sync `DynBeam` both underperformed `exact-m5`'s linear + surgical `F3`/`F4` micro-fork schedule on the 8-core M5 Air.
  - Direct-L1 `lut_rows` (`rps=1/2`) and 30-prompt hard-label drafter adaptation (`+23.32%` vs `+26.87%` stock) both failed to beat the defaults on unseen `dev[:9]`.

---

## 4. Verification & benchmark results

### Bit-exact 200K-vocab score parity
- **`ctx=0` (`dev[:3]`, 256 tokens)** ([exact-m5-parity.jsonl](../evidence/m5/exact-m5-parity.jsonl)): **0 / 2,295** unequal 200,058-vocab raw score vectors across `exact-m5`, `exact-upstream`, and `exact-linear4`.
- **`ctx=1280` (`code-0`, 64 tokens across the 1024-token sliding-window + split-K boundary)** ([exact-m5-parity-1280.jsonl](../evidence/m5/exact-m5-parity-1280.jsonl)): **0 / 126** unequal score rows across `exact-m5` and `exact-upstream`.
- **Full Metal test suite (`INK_METAL_TEST=1 scripts/test.sh`):** **186 / 186** tests passing (including `v3_fork` proposal/tree commit tests and `FastModel` Metal bit-exactness tests).
- **Updated `v3_fork` parity (`ctx=0`, `dev[:3]`, 256 tokens):** **0 / 765** unequal 200,058-vocab score rows with `F3`/`F4` micro-forks active.

### Quiet-machine development split (`dev[:9]`, 54 runs, 100% exact)
Counterbalanced mirror-symmetric 3-way run on AC ([exact-m5-dev9.json](../evidence/m5/exact-m5-dev9.json)):

| Domain (`dev[:9]`) | `serial` | `exact-upstream` (upgraded verifier) | `exact-m5` | `exact-m5` vs `serial` | `exact-m5` vs `exact-upstream` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code (3 prompts) | 21.42 | 25.58 | **26.55** | **+23.9%** | +3.8% |
| Reasoning (3 prompts) | 21.24 | 27.33 | **30.31** | **+42.7%** | +10.9% |
| Prose (3 prompts) | 21.00 | 22.84 | **24.55** | **+16.9%** | +7.5% |
| **Pooled (9 prompts)** | **21.22** | **25.11 (+18.4%)** | **26.93** | **+26.9%** | **+7.3%** |

At longer contexts on `dev[:3]` (128 tokens, counterbalanced, 100% exact): **+36.2%** at `ctx=512` (`23.54` vs `17.29 tok/s`) and **+43.5%** at `ctx=1280` (`24.16` vs `16.83 tok/s`).

### 36-prompt held-out qualification (360 runs, 80.9 minutes continuous AC, 100% exact)
The strict `./inkling benchmark --suite held` pre-check aborted during the initial serial reference on macOS background VM flags (`['pageouts', 'paging']`), as expected on 16 GB macOS; `bench.py`'s strict gate was kept untouched. The complete uninterrupted 36-prompt × 5-rep counterbalanced held-out evaluation ran with `bench.py`'s exact prompt shuffle (`seed=1954`), per-rep arm flip, AC power check, and full per-trial telemetry ([exact-m5-held.json](../evidence/m5/exact-m5-held.json)):

| Population | Pairs (prompts) | `serial` tok/s | `exact-m5` tok/s | Pooled speedup | Paired geomean | 95% stratified CI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **All held-out pairs** | 180 (36) | 17.97 | **22.47** | **+25.00%** | **+25.57%** | [+24.05%, +27.12%] |
| **Resident pairs** (0 model paging / swap growth) | 172 (36) | 17.91 | **22.37** | **+24.92%** | **+25.41%** | [+23.83%, +26.90%] |
| **Strict zero-issue pairs** (`analysis.summarize()`) | 78 (35) | 17.92 | **22.39** | **+24.99%** | **+25.52%** | [+23.98%, +27.06%] |

Per-domain held-out breakdown (all 180 pairs, 360/360 exact, zero swap growth across all 360 runs):
- **Reasoning (12 prompts):** `17.98 → 25.40 tok/s` (**+41.36%** geomean, CI `[+38.43%, +43.87%]`)
- **Code (12 prompts):** `18.01 → 21.74 tok/s` (**+20.86%** geomean, CI `[+18.87%, +23.43%]`)
- **Prose (12 prompts):** `17.93 → 20.76 tok/s` (**+15.88%** geomean, CI `[+13.00%, +18.67%]`)

### Matched 20-minute AC soaks (pre-load cooldown, identical overnight host)
All three modes ran full 1,200-second AC soaks on the same prompt (`context=19`, 256 tokens) after 10-minute pre-load thermal recovery ([soak-ac-serial-v2.json](../evidence/m5/soak-ac-serial-v2.json), [soak-ac-exact-upstream.json](../evidence/m5/soak-ac-exact-upstream.json), [soak-ac-exact-m5.json](../evidence/m5/soak-ac-exact-m5.json)):

| Mode | Requests | Exact | Clean (`[]`) | Model paging | Sustained tok/s | 5-min windows (tok/s) | Left `nominal` | vs `serial` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `serial` | 88 | 88/88 | 80 | 1 | 19.01 | `21.13 → 18.94 → 18.17 → 17.75` | 130.9 s | — |
| `exact-upstream` | 97 | 97/97 | 63 | 3 | 21.11 | `23.69 → 20.99 → 20.04 → 19.60` | 92.8 s | +11.0% |
| **`exact-m5`** | **106** | **106/106** | **64** | **0** | **23.09** | **`25.77 → 23.23 → 21.92 → 21.35`** | **159.2 s** | **+21.4% (+9.4% vs up)** |

`exact-m5` sustained **99.6% duty**, stayed thermally `nominal` **28 s longer than `serial`** and **66 s longer than `exact-upstream`**, completed **+20.5% more requests** in 20 minutes, and experienced **zero model paging** across all 106 requests.
