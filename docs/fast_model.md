# `FastModel` (`fast-serial` / `fast-m5`): Zero-RHT Loop-Aware `LM2`/`LM3` Record-Speed Engine

`FastModel` breaks through LookAtMyQuant's 32 GB/s 12-bit scalar-LUT silicon ceiling on the 8-core Apple M5 GPU by streaming-repacking the local 8.85 GB weights into a zero-RHT, constant-cache Lloyd-Max format. The current Phase 3 format (`inkling2-fast-lm-v3`) is **8.82 GB on disk** — smaller than LookAtMyQuant's 8.85 GB — and peaks at **9,495 MB Metal** on held-36. In normal interactive (`nominal` thermal) use it runs at **~55 tok/s average** (**55.20 tok/s** nominal held-out mean, **62.25 tok/s** held-out peak, **68.30 tok/s** settle, up to **75.6 tok/s** in live tool-calling — **~2.6×–3.1×** over LookAtMyQuant's ~21.2 tok/s starting baseline). Across a continuous 19.5-minute fanless thermal soak over all 36 held-out prompts it sustains **36.61 tok/s** (**2.04×** vs **17.97 tok/s** LookAtMyQuant `serial`; reasoning **41.97 tok/s**), with **100% bit-exact greedy speculative parity** (`0.000e+00` max 200K-vocab logit diff between `T=1` and `T=4`/`T=8`, **111/111** exact benchmark pairs) and **98.87% top-5 / 85.94% top-1** agreement against LookAtMyQuant.

Phase 2 (`inkling2-fast-lm-v2`, 8.90 GB, 2.03×) results are kept below for comparison.

```sh
# 1. One-time streaming repack (never modifies .local/weights/). Defaults emit inkling2-fast-lm-v3:
#    --moe-codec lm_mix, --attn-bits 4 --attn-gs 128, --head-codec tiered
PYTHONPATH=src:.local/upstream .venv/bin/python -m inkbench.fast_repack --moe-codec lm_mix --verify --out .local/weights_fast

# Optional: compact Q3_gs128 dense attention (v3-q3; slower under throttling, see §3)
#   ... -m inkbench.fast_repack --attn-bits 3 --verify --out <dir>
# Reproduce the Phase 2 (v2) layout:
#   ... -m inkbench.fast_repack --attn-bits 4 --attn-gs 64 --head-codec q4 --verify --out <dir>

# 2. Generate or chat with bit-exact speculative decoding
./inkling generate --mode fast-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
./inkling chat --mode fast-m5 --tokens 512
```

---

## 1. Architecture: Escaping the 32 GB/s 12-bit LUT Wall Without Blowing 16 GB RAM

On the 8-core base M5 GPU, LookAtMyQuant's periodic trellis MoE hits ~32 GB/s effective bandwidth (`126B` random 12-bit `half` LUT lookups/sec) against `112.5 GB/s` DRAM bandwidth, and executes 192+ Hadamard rotations (RHTs) per forward pass.

`fast_repack.py` ([src/inkbench/fast_repack.py](../src/inkbench/fast_repack.py)) solves both bottlenecks while keeping the model resident on a 16 GB MacBook Air.

### MoE (unchanged since Phase 2)

1. **Exact RHT folding (zero runtime rotations):** Every trellis matrix (`qkv`, `o`, `lm_head`, and non-NVFP4 MoE experts) folds both `signs_in` and `signs_out` exactly into the weight matrix (`W_folded = R_out^T Q R_in`, verified `cos = 1.000000` across all 24 layers); native NVFP4 experts (`fid == 7`) are already unrotated and skip both folds (`cos = 1.000000`).
2. **Loop-Aware Lloyd-Max `LM2_gs64 + LM3_gs128` MoE (`7.96 GB`):**
   - LookAtMyQuant's 8.85 GB MoE averages `2.589 bpw`. Uniformly repacking all 24 layers to 3-bit affine (`Q3_gs128`, `3.25 bpw`) bloated the model to `10.88 GB` (`11.08 GB` active), tipping 16 GB macOS into swap whenever user apps were open.
   - **Zero-bias symmetric Gaussian Lloyd-Max** (`1` FP16 scale per group, **no bias array**, 2-pass least-squares scale fit) improves both accuracy and bandwidth:
     - **`LM3_gs128` (`3.125 bpw`):** 8 centroids as 3-bit codes decoded via a **256-byte `constant half2 kLM3_PAIR[64]`** table. **22%** lower MSE than uniform `Q3_gs128` (`cos = 0.9831` vs `0.9783`) at **95.1 GB/s** (`1.92×` faster than pure-ALU `Q3_gs128`).
     - **`LM2_gs64` (`2.250 bpw`):** 4 centroids as 2-bit codes decoded via a **2 KB `constant half4 kLM2_BYTE[256]`** table (4 weights per constant load). **24%** lower MSE than uniform `Q2_gs64` (`cos = 0.9405` vs `0.9218`) at **82.0 GB/s**.
   - **Loop-aware bit allocation:** The 12 looped layers (`L06..L17`, visited 3× per token = 75% of layer visits) use `LM2_gs64` only for experts with original LAMQ bitrate `<= 2.25 bpw` (`--lm-loop-thresh`); the 12 outer layers use `LM2_gs64` at `<= 2.50 bpw` (`--lm-once-thresh`) and `LM3_gs128` above. This puts **49.0% of all layer visits** on `LM3_gs128`.
3. **Single-launch mixed `LM2`/`LM3` Metal MoE kernels (`c1..c8`, `sg=4, rps=2`):** `make_t1_lm_mix_kernel` and `make_grouped_lm_mix_kernel` ([src/inkbench/fast_model.py](../src/inkbench/fast_model.py)) dispatch both codecs in one launch with zero warp divergence and **100% bit-identical FP32 reduction order** across `T=1` and `T=2..32`. This codec already saturates most of the M5 Air's ~100+ GB/s DRAM bus, so Phase 3 left it unchanged and targeted the non-MoE path.

### Phase 3 (`inkling2-fast-lm-v3`) dense, head and decoder changes

4. **Pure-ALU `half4`-FMA dense kernels (`_emit_hacc_fn`):** Attention linears (`qkv_stage`, `o_stage`) default to `Q4_gs128` (`--attn-bits 4 --attn-gs 128`; `--attn-bits 3` gives `Q3_gs128`). Every `T` shares the same per-row dot, so `T=1` vs `T=2..32` is **`0.000e+00`** bit-exact. Repack cosines: `qkv` `0.9940–0.9957`, `o` `0.9942–0.9950`.
5. **1-launch fused 8576-row split-QKV (`fused_split_qkv_f32`):** One launch covers the `[q | k | v | rel | o_gate]` rows. This replaces 90 split-QKV launches per forward with 30 and removes the duplicated `self.qro` weights (~90 MB RAM saved).
6. **Tiered frequency-ordered `lm_head` (`--head-codec tiered`) + fused argmax:** Rows in `bucket_order` are stored as `Q4_gs128` (buckets 0..3), `Q3_gs128` (bucket 4) and `LM2_gs64` (buckets 5..7), cutting `lm_head` DRAM traffic by ~90 MB/step (128 MB vs 218 MB). `make_fused_lmhead_argmax_kernel` does `LM_HEAD + argmax` in one launch without materializing `[T, 200058]` logits.
7. **Zero-copy speculative conv:** 5 Metal conv kernels write `hist[1, 3+T, C]` directly into `Inkling2Cache._spec_conv_full` during speculative verify (`2 <= T <= 32`). This eliminates 192 `mx.concatenate` GPU launches (`0.88–1.20 ms → 0.006 ms`, `0.000e+00` exact).
8. **Fixed-shape single-slab `DynamicShortlist`** ([src/inkbench/m5_decode.py](../src/inkbench/m5_decode.py)): `DYN_BASE_LIMIT = 12288` frequency rows + `DYN_EXTRA_CAP = 512` prompt/online rows (12,800 rows, 15.7 MB) in `Q4_gs128`, extracted zero-copy from head Tier 0, scored with a single-slab `qmm` and a `valid_n` mask so the compiled rollout never retraces. New tokens are batched via `ingest(..., min_batch=16)`.
9. **`B=2` dual-branch trees:** `compiled_dual_rollout` extends both the top-1 chain and the step-1 runner-up chain in one batched head read. The scheduler then picks from the 10 `(la, lb)` topologies in `DUAL_TREE_SHAPES` (widths 3..8) alongside `F3`/`F4` micro-forks. `allow_d2=True` widens draft depths to `2/3/4/5/7`. These are enabled on `fast-m5` only. `exact-m5` keeps `enable_dual_tree=False`, which measured faster on LAMQ's static 16K head.
10. **`AdaptiveVerifyCost` (`adaptive_curve=True` on `fast-m5`):** Starts from the measured nominal curve `FAST_M5_LINEAR_SHORT` (`T1=23.78 … T8=66.78 ms`). It updates per-width multipliers and the draft-latency estimate from live round timings, tracking fanless M5 Air `nominal → fair` throttling (deep-`fair` measured `T1=31.11 … T8=102.38 ms`). Under throttling, `effective_max_T()` caps width at `5`.

| Verify width `T` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 nominal (ms) | 23.78 | 32.55 | 40.91 | 46.46 | 50.63 | 56.49 | 61.64 | 66.78 |
| v3 deep `fair` (ms) | 31.11 | 41.52 | 52.42 | 66.70 | 78.48 | 86.30 | 92.75 | 102.38 |
| v2 nominal (ms, Phase 2) | 24.41 | 30.08 | 34.30 | 39.07 | 43.22 | 48.58 | 55.04 | 60.98 |

---

## 2. Verification & Quantitative Quality vs LookAtMyQuant

### Repack & bit-exact verification ([fast_model_p3_quality_dev9.json](../evidence/m5/fast_model_p3_quality_dev9.json))
- **All 24 layers verified (`--verify`):** pre-quant RHT fold `cos = 1.0`, bit-pack exactness `1.0`, `LM3` roundtrip `cos = 0.9787–0.9833`, `LM2` roundtrip `cos = 0.9380–0.9421`, `qkv` `Q4_gs128` `cos = 0.9940–0.9957`, `o` `Q4_gs128` `cos = 0.9942–0.9950`.
- **Full-model 200K-vocab verify parity:** `T=4 vs T=1` and `T=8 vs T=1` both `max_logit_diff = 0.000e+00`, `argmax_exact = True`.
- **Exact benchmark pairs:** **111/111** (72 held + 12 long-ctx + 27 dev).
- **Unit & Metal tests (`INK_METAL_TEST=1 scripts/test.sh`):** **186 / 186** passing.

### Quality vs pinned 8.85 GB LookAtMyQuant (`dev[:9]`, 1,152 teacher-forced tokens)

| Domain (`dev[:9]`) | v3 Top-1 | v3 Top-5 | v3 Mean KL | v2 Top-1 | v2 Top-5 | v2 Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning (384 tok) | **91.1%** | **99.5%** | **0.0880** | 91.7% | 99.7% | 0.0829 |
| Code (384 tok) | **86.5%** | **99.0%** | **0.1275** | 83.3% | 98.7% | 0.1409 |
| Prose (384 tok) | **80.2%** | **98.2%** | **0.1661** | 83.1% | 98.4% | 0.1551 |
| **Overall (1,152 tok)** | **85.94%** (`990`) | **98.87%** (`1139`) | **0.1272 nats** | 86.02% (`991`) | 98.96% (`1140`) | 0.1263 nats |

v3 teacher-forced NLL is `0.4919` vs LAMQ `0.3263` (perplexity ratio `1.1801`). v2 figures are from [fast_model_quality_dev9.json](../evidence/m5/fast_model_quality_dev9.json).

---

## 3. Engineering Finding: Fanless M5 Air Thermal & Quality Ablation

The M5 Air drops from `nominal` to `fair` within a sustained run, so the dense codec was chosen by deep-`fair` verify latency, sustained held-36 throughput and quality, not nominal speed. Clean 3-checkpoint comparison ([fast_model_p3_quality_dev9.json](../evidence/m5/fast_model_p3_quality_dev9.json)):

| Checkpoint | Dense / `lm_head` | Disk | Top-1 | Top-5 | Mean KL | Deep-`fair` `T5` | Held-36 sustained |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2` (Phase 2) | `Q4_gs64` / canonical `Q4_gs64` | 8.90 GB | 86.02% | 98.96% | 0.1263 | 94.02 ms | 36.49 tok/s |
| `v3-q3` | `Q3_gs128` / tiered | 8.74 GB | 84.03% | 98.96% | 0.1853 | 89.29 ms | 35.32 tok/s |
| **`v3` (default)** | **`Q4_gs128` / tiered** | **8.82 GB** | **85.94%** | **98.87%** | **0.1272** | **78.48 ms** | **36.61 tok/s** |

- **`v3-q3`** is the smallest checkpoint, but its `Q3` bit-shift ALU unpack throttled harder in the 20-minute `fair` soak (`T5 = 89.29 ms`, held-36 `35.32 tok/s`). It also raised KL by +46% (`0.1853` vs `0.1272 nats`, `84.03%` top-1).
- **`v3`** keeps `v2` quality (within `0.08` pt top-1, `0.09` pt top-5, `+0.0009 nats` KL). It has the fastest deep-`fair` verify (`T5 = 78.48 ms`, −16.5% vs `v2`) and sets the sustained held-36 record.

---

## 4. Phase 3 Benchmark Results (`inkling2-fast-lm-v3`, 8.82 GB, 111 / 111 Pairs Exact)

All runs used AC power, counterbalanced `AB / BA` ordering and exact greedy token equality checks on every pair. `fast-m5` runs with `DynamicShortlist`, `enable_dual_tree=True`, `allow_d2=True` and `adaptive_curve=True`.

### 36-prompt held-out qualification ([fast_model_p3_held36_r2.json](../evidence/m5/fast_model_p3_held36_r2.json), 72 pairs, 72/72 exact, 53/72 clean)

| Engine / Mode | Weights | Exactness | Interactive (`nominal` tok/s) | Peak / Burst (`tok/s`) | Sustained 20-min Soak (`tok/s`) | Reasoning | Code | Prose | vs LAMQ `serial` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LookAtMyQuant `serial` (Phase 1) | 8.85 GB | ref | ~21.2 | 21.5 | 17.97 | 17.98 | 18.01 | 17.93 | 1.00× |
| LookAtMyQuant `exact-m5` (Phase 1) | 8.85 GB | 100% exact (`360/360`) | 26.93 | 31.0 | 22.47 | 25.40 | 21.74 | 20.76 | 1.25× (+25.6% gm) |
| `fast-m5` v2 (Phase 2) | 8.90 GB | 100% exact (`72/72`) | ~46–50 | 56.5–63.1 | 36.49 | 41.21 | 36.18 | 33.81 | 2.03× |
| **`fast-serial` v3** | **8.82 GB** | ref | **41.77** | **42.34** | **31.01** | **30.62** | **32.13** | **31.13** | **~2.0× interactive / 1.73× soak** |
| **`fast-m5` v3** | **8.82 GB** | **100% exact (`72/72`)** | **55.20** | **62.25** (`68.30` settle / `75.6` live) | **36.61** | **41.97** | **37.14** | **33.49** | **~2.6×–3.1× interactive / 2.04× soak** |

- **`fast-m5` vs `fast-serial` (v3):** **+18.98% paired geomean** (+18.06% pooled; 95% CI `[+16.73%, +21.31%]`; **+18.02%** on 53 clean pairs vs 34/72 clean in v2; reasoning **+36.57%**, code **+15.21%**, prose **+7.05%**). The ratio is below v2's +20.04% mainly because v3 `fast-serial` is itself faster (`31.01` vs `30.54 tok/s`).
- **Nominal-thermal pairs (3):** `fast-serial` `41.77` → `fast-m5` **`55.20 tok/s`** mean.
- Peak Metal: **9,495 MB**.

### `dev[:9]` × 3 & long context ([fast_model_p3_dev9_r3.json](../evidence/m5/fast_model_p3_dev9_r3.json), [fast_model_p3_long_ctx.json](../evidence/m5/fast_model_p3_long_ctx.json))

Both suites started in `fair` thermal state: long-context immediately after the 19.5-min held-36 soak, and `dev[:9]` after the 27-min held + long-context run. They are therefore not like-for-like with the Phase 2 quiet-machine rows below.

| Suite (100% exact) | Pairs | `fast-serial` | `fast-m5` | Paired Geomean (95% CI) | Peak `fast-m5` | Peak Metal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev[:9]`, `ctx=0` (3 reps) | 27/27 | 31.06 | **37.03** | **+19.41%** `[+17.66, +21.14]` (+21.99% clean) | 45.86 (`53.2` settle) | 9,431 MB |
| `dev[:3]`, `ctx=512` (2 reps) | 6/6 | 30.04 | **38.69** | **+30.48%** `[+13.82, +53.92]` (reasoning +53.92%) | 49.06 | 9,567 MB |
| `dev[:3]`, `ctx=1280` (2 reps) | 6/6 | 26.17 | **32.91** | **+25.66%** `[+13.91, +35.01]` (code +35.01%) | 34.80 | 9,868 MB |

---

## 5. Phase 2 Results (`inkling2-fast-lm-v2`, 8.90 GB) — Historical

Phase 2 used row-exact `make_alu_q4_dense_kernel` `Q4_gs64` dense kernels (faster than `mx.quantized_matmul`, which is not row-exact between `T=1` and `T=2..8`), a canonical-order `Q4_gs64` `lm_head`, a static `24K` shortlist (`FAST_SHORTLIST_LIMIT = 24576`), linear + `F3`/`F4` `v3_fork` drafting and a fixed `24.41–60.98 ms` verify curve. Quiet-machine runs on AC with user apps closed:

| Suite (100% exact) | Pairs | `fast-serial` | `fast-m5` | Paired Geomean | Peak `fast-m5` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-36 ([fast_model_held36_r2.json](../evidence/m5/fast_model_held36_r2.json), 19.7 min AC) | 72/72 | 30.54 | **36.49** | **+20.04%** `[+16.05, +24.20]` (+19.92% on 34 clean) | 56.5–63.1 |
| `dev[:9]`, `ctx=0` ([fast_model_dev9_r3.json](../evidence/m5/fast_model_dev9_r3.json), 3 reps) | 27/27 | 29.86 | **35.07** | **+17.92%** (+18.92% clean) | 59.30 (`63.07` settle) |
| `dev[:3]`, `ctx=512` ([fast_model_long_ctx.json](../evidence/m5/fast_model_long_ctx.json)) | 6/6 | 31.70 | **40.06** | **+26.83%** (reasoning +42.2%) | 45.05 (`52.95` settle) |
| `dev[:3]`, `ctx=1280` | 6/6 | 30.74 | **38.33** | **+25.12%** (reasoning +35.8%) | 41.69 |

Held-36 v2 per-domain: reasoning **41.21** (+35.22%), code **36.18** (+17.20%), prose **33.81** (+9.15%).

---

## 6. Zero-Overhead Drafter Distillation Pipeline (`drafter_tune.py`)

[src/inkbench/drafter_tune.py](../src/inkbench/drafter_tune.py) provides an end-to-end MLX multi-step distillation pipeline (`collect` → `train` → `apply_adapter`) over 30 strictly disjoint prompts (verified by `tests/test_fast_engine.py` to share zero exact matches, substrings, or 6-word phrases with any benchmark prompt), supporting both cached `--head-only` training (~20–45s) and `--train-3layers --lora-rank N` with a differentiable GQA SDPA path, plus load-time LoRA merging (`merge_lora=True`) and 8-bit RNN head quantization for zero extra inference launches.

**Empirical finding on 30-prompt hard-label distillation:**
- The stock `default` drafter (`mtp_4bit.safetensors`) already aligns tightly with the `8.90 GB` v2 `LM2`/`LM3` `FastModel` (`ar_accept = 2.438` at `32K` shortlist, `s1 = 75.2%`).
- On pinned LookAtMyQuant (`dev[:9]` × 2, [lamq_v3fork_and_adapter_dev9.json](../evidence/m5/lamq_v3fork_and_adapter_dev9.json)), the 30-prompt hard-label head adapter improved offline validation acceptance (`2.195 → 2.238`) but slightly overfit on unseen `dev[:9]` (`+23.32%` vs `+26.87%` stock `default`).
- Therefore, **stock `default` remains the default drafter** for both `exact-m5` and `fast-m5`, while `--drafter-adapter PATH` is cleanly wired across the CLI for users distilling on larger domain-specific corpora.
