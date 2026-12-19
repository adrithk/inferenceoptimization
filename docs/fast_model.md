# `FastModel` (`fast-serial` / `fast-m5`): Zero-RHT Loop-Aware `LM2`/`LM3` Record-Speed Engine

`FastModel` breaks through LookAtMyQuant's 32 GB/s 12-bit scalar-LUT silicon ceiling on the 8-core Apple M5 GPU by streaming-repacking the local 8.85 GB weights into an **8.90 GB** zero-RHT, constant-cache Lloyd-Max format (`inkling2-fast-lm-v2`), delivering **2.03× sustained throughput across all 36 held-out prompts** (**36.49 vs 17.97 tok/s** LookAtMyQuant `serial`) and **56.5–63.1 tok/s peak burst** while preserving **100% bit-exact greedy speculative parity** (`0.000e+00` max 200K-vocab logit diff between `T=1` and `T=4`/`T=8`, `111/111` exact quiet benchmark pairs) and **98.96% top-5 agreement** (`99.7%` on reasoning) against LookAtMyQuant.

```sh
# 1. One-time streaming repack (~2 min, <2 GB peak RAM; never modifies .local/weights/)
PYTHONPATH=src:.local/upstream .venv/bin/python -m inkbench.fast_repack --moe-codec lm_mix --verify --out .local/weights_fast

# 2. Generate or chat with bit-exact speculative decoding
./inkling generate --mode fast-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
./inkling chat --mode fast-m5 --tokens 512
```

---

## 1. Architecture: Escaping the 32 GB/s 12-bit LUT Wall Without Blowing 16 GB RAM

On the 8-core base M5 GPU, LookAtMyQuant's periodic trellis MoE hits ~32 GB/s effective bandwidth (`126B` random 12-bit `half` LUT lookups/sec) against `112.5 GB/s` DRAM bandwidth, and executes 192+ Hadamard rotations (RHTs) per forward pass.

`fast_repack.py` ([src/inkbench/fast_repack.py](../src/inkbench/fast_repack.py)) solves both bottlenecks while keeping the resident model footprint matched to LookAtMyQuant (`8.90 GB` on disk / `9.15 GB` active vs `8.85 GB` LAMQ) so it stays completely resident on a 16 GB MacBook Air:

1. **Exact RHT folding (zero runtime rotations):** Every trellis matrix (`qkv`, `o`, `lm_head`, and non-NVFP4 MoE experts) folds both `signs_in` and `signs_out` exactly into the weight matrix (`W_folded = R_out^T Q R_in`, verified `cos = 1.000000` across all 24 layers); native NVFP4 experts (`fid == 7`) are already unrotated and skip both folds (`cos = 1.000000`).
2. **Loop-Aware Lloyd-Max `LM2_gs64 + LM3_gs128` MoE (`7.96 GB`):**
   - LookAtMyQuant's 8.85 GB MoE averages `2.589 bpw`. Uniformly repacking all 24 layers to 3-bit affine (`Q3_gs128`, `3.25 bpw`) bloated the model to `10.88 GB` (`11.08 GB` active), tipping 16 GB macOS into swap whenever user apps were open.
   - Replacing uniform affine quantization with **zero-bias symmetric Gaussian Lloyd-Max** (`1` FP16 scale per group, **no bias array**, 2-pass least-squares scale fit) improves both accuracy and bandwidth simultaneously:
     - **`LM3_gs128` (`3.125 bpw`):** 8 centroids packed as 3-bit codes (`packed_uint3`, 96 bits / 32 weights) decoded via a **256-byte `constant half2 kLM3_PAIR[64]`** register/constant-cache table. Reduces quantization MSE by **22%** vs uniform `Q3_gs128` (`cos = 0.9831` vs `0.9783`) and hits **95.1 GB/s** (`1.92×` faster than pure-ALU `Q3_gs128`, `12.56 ms` vs `24.13 ms` on cold-DRAM 48-visit `T=1`).
     - **`LM2_gs64` (`2.250 bpw`):** 4 centroids packed as 2-bit codes (`uint2`, 64 bits / 32 weights) decoded via a **2 KB `constant half4 kLM2_BYTE[256]`** constant-cache table (unpacking 4 weights per byte in 1 constant load). Reduces quantization MSE by **24%** vs uniform `Q2_gs64` (`cos = 0.9405` vs `0.9218`) and hits **82.0 GB/s** (`2.30×` faster than `Q3_gs128`, `10.49 ms`).
   - **Loop-aware bit allocation:** The 12 looped layers (`L06..L17`, visited 3× per token = 75% of layer visits) keep `LM3_gs128` for every expert with original LAMQ bitrate `> 2.25 bpw` (`LM2_gs64` only on `<= 2.25 bpw`); the 12 outer layers (`L00..L05` and `L18..L23`, visited 1×) use `LM2_gs64` on `<= 2.50 bpw` and `LM3_gs128` above. This puts **49.0% of all layer visits** on `LM3_gs128` in `8.90 GB` total.
3. **Single-launch mixed `LM2`/`LM3` Metal MoE kernels (`c1..c8`, `sg=4, rps=2`):**
   - `make_t1_lm_mix_kernel` and `make_grouped_lm_mix_kernel` ([src/inkbench/fast_model.py](../src/inkbench/fast_model.py)) dispatch `LM2` and `LM3` experts inside one kernel launch with zero warp divergence (one expert per `threadgroup_position_in_grid.y` work unit), factoring `sc_f` outside the 8 `dot`s (`s_loc += dot(...); acc = fma(s_loc, sc_f, acc);`) and preserving **100% bit-identical FP32 reduction order** across `T=1` and `T=2..32`.
   - `sg=4, rps=2` beat both `sg=8, rps=2` and `sg=8, rps=4` across `T=1..8` on the real 24-layer model.
4. **Row-exact `half4` Q4 dense kernels (`qkv`, `o`, `lm_head`):**
   - MLX `mx.quantized_matmul` is not row-exact between `T=1` and `T=2..8` (`max_diff` up to `1.95e-3`), which breaks speculative exactness.
   - Our custom `make_alu_q4_dense_kernel` (`half4` unpack, `#pragma clang loop unroll(disable)`, adaptive occupancy `T<=2: sg=2, rps=1`, `T<=4: sg=4, rps=1`, `T<=8: sg=8, rps=1`) runs **faster than `mx.quantized_matmul` on cold 24-layer DRAM** (`8.21 vs 9.12 ms` at `T=1`, `8.65 vs 9.60 ms` at `T=4`) while maintaining **`0.0e+00`** bit-exact equality across `T=1..32`.
5. **Calibrated `fast-m5` speculative decoder (`v3_fork` + `24K` shortlist):**
   - Uses `FastModel`'s measured verify curve (`FAST_M5_LINEAR_SHORT`: `T=1: 24.41 ms`, `T=2: 30.08 ms`, `T=3: 34.30 ms`, `T=4: 39.07 ms`, `T=5: 43.22 ms`, `T=6: 48.58 ms`, `T=7: 55.04 ms`, `T=8: 60.98 ms`), surgical zero-extra-draft `F3`/`F4` micro-forks (`v3_fork`), and `FAST_SHORTLIST_LIMIT = 24576` (measured `+0.43%` over `16K` and `+1.4%` over `32K` on interleaved `dev[:6]`).

---

## 2. Verification & Quantitative Quality vs LookAtMyQuant

### Repack & bit-exact verification ([fast_model_quality_dev9.json](../evidence/m5/fast_model_quality_dev9.json))
- **All 24 layers verified (`--verify`):** `qkv_fold_cos = 1.000000`, `o_fold_cos = 1.000000`, `gu/dn` trellis & NVFP4 fold `cos = 1.000000`, `lm2`/`lm3` bit-pack exactness `1.000000`, `LM3` roundtrip `cos = 0.9787–0.9833`, `LM2` roundtrip `cos = 0.9380–0.9421`, `lm_head` Q4 `cos = 0.995899`.
- **Full-model 200K-vocab verify parity (`T=1` serial vs `T=4` and `T=8` batch):**
  - `T=4 vs T=1`: `max_logit_diff = 0.000e+00`, `argmax_exact = True`
  - `T=8 vs T=1`: `max_logit_diff = 0.000e+00`, `argmax_exact = True`
- **Unit & Metal tests (`INK_METAL_TEST=1 scripts/test.sh`):** **161 / 161** passing (including `MetalKernelExactness` covering `Q4` dense `T=1..8` and mixed `LM2`/`LM3` `c1..c8` raw float-bit equality + FP64 reference accuracy).

### Quality comparison vs pinned 8.85 GB LookAtMyQuant (`dev[:9]`, 1,152 teacher-forced tokens)

| Domain (`dev[:9]`) | Top-1 Agreement | Top-5 Hit Rate | Mean KL (`LAMQ \|\| Fast`) |
| --- | ---: | ---: | ---: |
| Reasoning (384 tok) | **91.7%** | **99.7%** | **0.0829 nats** |
| Code (384 tok) | 83.3% | 98.7% | 0.1409 nats |
| Prose (384 tok) | 83.1% | 98.4% | 0.1551 nats |
| **Overall (1,152 tok)** | **86.02%** (`991/1152`) | **98.96%** (`1140/1152`) | **0.1263 nats** |

---

## 3. Quiet-Machine Benchmark Results (111 / 111 Pairs 100% Exact)

All quiet benchmarks ran on AC power with user apps closed, counterbalanced `AB / BA` prompt ordering, and exact greedy token equality checked on every pair.

### 36-prompt held-out qualification ([fast_model_held36_r2.json](../evidence/m5/fast_model_held36_r2.json), 72 pairs / 144 runs, 19.7 min continuous AC)

| Engine / Mode | Weights | Exactness | Sustained Held-36 Pooled (`tok/s`) | Peak Burst (`tok/s`) | Reasoning (`tok/s`) | Code (`tok/s`) | Prose (`tok/s`) | vs LAMQ `serial` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LookAtMyQuant `serial` (Phase 1) | 8.85 GB | ref | 17.97 | 21.2 | 17.98 | 18.01 | 17.93 | 1.00× |
| LookAtMyQuant `exact-m5` (Track 1) | 8.85 GB | 100% exact (`360/360`) | 22.47 | 31.0 | 25.40 | 21.74 | 20.76 | **1.25×** (+25.6% gm) |
| **`FastModel` `fast-serial`** | **8.90 GB** | ref (`99.0%` top-5 vs LAMQ) | **30.54** | **41.8** | **30.38** | **30.81** | **30.97** | **1.70×** (+70.0%) |
| **`FastModel` `fast-m5`** | **8.90 GB** | **100% exact (`72/72`)** | **36.49** | **56.5–63.1** | **41.21** | **36.18** | **33.81** | **2.03×** (+103.0%) |

- **`fast-m5` vs `fast-serial` on held-36:** **+20.04% paired geometric mean** (prompt-level 95% CI `[+16.05%, +24.20%]`; **+19.92%** on the 34 strict zero-issue pairs; reasoning **+35.22%**, code **+17.20%**, prose **+9.15%**).

### Quiet `dev[:9]` × 3 & Long-Context Scaling ([fast_model_dev9_r3.json](../evidence/m5/fast_model_dev9_r3.json), [fast_model_long_ctx.json](../evidence/m5/fast_model_long_ctx.json))

| Suite (100% exact) | Pairs | `fast-serial` (`tok/s`) | `fast-m5` (`tok/s`) | Paired Geomean | Peak `fast-m5` (`tok/s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dev[:9]`, `ctx=0` (3 reps, 7.6 min) | 27/27 | 29.86 | **35.07** | **+17.92%** (+18.92% clean) | **59.30** (`63.07` settle) |
| `dev[:3]`, `ctx=512` (2 reps, sustained) | 6/6 | 31.70 | **40.06** | **+26.83%** (reasoning +42.2%) | **45.05** (`52.95` settle) |
| `dev[:3]`, `ctx=1280` (2 reps, sustained) | 6/6 | 30.74 | **38.33** | **+25.12%** (reasoning +35.8%) | **41.69** |

---

## 4. Zero-Overhead Drafter Distillation Pipeline (`drafter_tune.py`)

[src/inkbench/drafter_tune.py](../src/inkbench/drafter_tune.py) provides an end-to-end MLX multi-step distillation pipeline (`collect` → `train` → `apply_adapter`) over 30 strictly disjoint prompts (verified by `tests/test_fast_engine.py` to share zero exact matches, substrings, or 6-word phrases with any benchmark prompt), supporting both cached `--head-only` training (~20–45s) and `--train-3layers --lora-rank N` with a differentiable GQA SDPA path, plus load-time LoRA merging (`merge_lora=True`) and 8-bit RNN head quantization for zero extra inference launches.

**Empirical finding on 30-prompt hard-label distillation:**
- The stock `default` drafter (`mtp_4bit.safetensors`) already aligns tightly with our `8.90 GB` `LM2`/`LM3` `FastModel` (`ar_accept = 2.438` at `32K` shortlist, `s1 = 75.2%`).
- On pinned LookAtMyQuant (`dev[:9]` × 2, [lamq_v3fork_and_adapter_dev9.json](../evidence/m5/lamq_v3fork_and_adapter_dev9.json)), the 30-prompt hard-label head adapter improved offline validation acceptance (`2.195 → 2.238`) but slightly overfit on unseen `dev[:9]` (`+23.32%` vs `+26.87%` stock `default`).
- Therefore, **stock `default` remains the default drafter** for both `exact-m5` and `fast-m5`, while `--drafter-adapter PATH` is cleanly wired across the CLI for users distilling on larger domain-specific corpora.
