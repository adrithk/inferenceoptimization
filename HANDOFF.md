# Inkbench status & handoff

Updated 18 December 2026, Pacific time.

## Current status — Track 1 (strict pinned LAMQ ≥25%) & Track 2 (~55 tok/s interactive / 2.04× sustained Phase 3 `FastModel`) completed and verified

1. **Track 1 — Strict Pinned LookAtMyQuant 8.85 GB (`exact-m5` + `v3_fork`):**
   - Achieved **+25.57% paired geometric mean (+25.00% pooled)** on all 36 held-out prompts (`22.47` vs `17.97 tok/s`, 360/360 exact, [evidence/m5/exact-m5-held.json](evidence/m5/exact-m5-held.json)), **+21.4%** over 20-minute AC soaks (`23.09` vs `19.01 tok/s`, 0 model paging), and **+26.87% geomean** (`+39.73%` reasoning) on quiet `dev[:9]` with the newly integrated zero-extra-draft `F3`/`F4` micro-forks (`v3_fork`, [evidence/m5/lamq_v3fork_and_adapter_dev9.json](evidence/m5/lamq_v3fork_and_adapter_dev9.json), **0 / 765** 200K-vocab score mismatches).
   - See [docs/m5_decode.md](docs/m5_decode.md).

2. **Track 2 — Phase 3 `FastModel` (`inkling2-fast-lm-v3`, `fast-serial` / `fast-m5`):**
   - Streaming-repacks the local 8.85 GB weights (read-only) into **8.82 GB** (9,495 MB peak Metal on held-36): unchanged Loop-Aware zero-RHT `LM2_gs64 + LM3_gs128` MoE, pure-ALU `half4`-FMA `Q4_gs128` dense (`--attn-bits 3` for `Q3_gs128`), 1-launch fused 8576-row split-QKV, tiered `Q4_gs128`/`Q3_gs128`/`LM2_gs64` `lm_head` + fused `LM_HEAD + argmax`, and zero-copy `hist[1, 3+T, C]` speculative conv. `fast-m5` adds the 12,288 + 512-row `DynamicShortlist`, `B=2` dual-branch trees (`DUAL_TREE_SHAPES`, `allow_d2`) and `AdaptiveVerifyCost`.
   - **Interactive & Held-36** ([evidence/m5/fast_model_p3_held36_r2.json](evidence/m5/fast_model_p3_held36_r2.json), **72/72 exact**, 53/72 clean): **55.20 tok/s** normal interactive (`nominal` thermal) mean (**62.25** held-out peak, **68.30** settle, up to **75.6 tok/s** live tool-calling — ~2.6×–3.1× over the ~21.2 tok/s starting baseline); across the full 19.5-minute fanless thermal soak, `fast-serial` **31.01** → `fast-m5` **36.61 tok/s** (**2.04×** LAMQ `serial`, **1.63×** LAMQ `exact-m5`; **+18.98% geomean**, 95% CI `[+16.73%, +21.31%]`; reasoning **41.97**, code **37.14**, prose **33.49**).
   - **`dev[:9]` × 3** ([fast_model_p3_dev9_r3.json](evidence/m5/fast_model_p3_dev9_r3.json), 27/27 exact, started in `fair` after a 27-min soak): `31.06 → 37.03 tok/s` (+19.41% gm). **Long-context** ([fast_model_p3_long_ctx.json](evidence/m5/fast_model_p3_long_ctx.json), 12/12 exact, started in `fair`): **38.69 tok/s** at `ctx=512` (+30.48% gm) and **32.91 tok/s** at `ctx=1280` (+25.66% gm).
   - **Quality** ([fast_model_p3_quality_dev9.json](evidence/m5/fast_model_p3_quality_dev9.json)): `0.000e+00` `T=4`/`T=8` vs `T=1` logit diff; **98.87% top-5**, **85.94% top-1**, **0.1272 nats** KL vs LAMQ (1,152 `dev[:9]` tokens). `Q4_gs128` dense beat `Q3_gs128` (`v3-q3`: +46% KL, slower deep-`fair` verify) and `v2` (`deep-fair T5 = 94.02` vs **78.48 ms**).
   - **Phase 2 (`v2`, 8.90 GB)** for comparison: held-36 **36.49 tok/s** (2.03×, 72/72 exact; [fast_model_held36_r2.json](evidence/m5/fast_model_held36_r2.json)), 98.96% top-5 / 86.02% top-1 / 0.1263 nats.
   - Existing v2 `.local/weights_fast` must be re-repacked to get v3 (default flags now emit `inkling2-fast-lm-v3`). See [docs/fast_model.md](docs/fast_model.md).

3. **Zero-Overhead Drafter Distillation (`src/inkbench/drafter_tune.py` + `--drafter-adapter`):**
   - Complete MLX distillation pipeline (`collect` → `train` `--head-only` or `--train-3layers` with differentiable GQA SDPA → `apply_adapter` with load-time LoRA merging and 8-bit RNN head quantization) on 30 strictly disjoint prompts.
   - Controlled ablation showed 30-prompt hard-label adaptation overfit slightly vs the official multi-million-token `default` drafter on unseen `dev[:9]` (`+23.32%` vs `+26.87%`), so stock `default` remains the default while `--drafter-adapter` is available for larger domain corpora.

4. **Test Suite:** `INK_METAL_TEST=1 scripts/test.sh` passes **186 / 186** tests (including `MetalKernelExactness` for `Q4` dense and mixed `LM2`/`LM3` `c1..c8`, `v3_fork` unit tests, CLI/engine fail-closed checks, and 30-prompt disjointness tests).

## Quick checks

```sh
INK_METAL_TEST=1 scripts/test.sh
./inkling generate --mode exact-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
PYTHONPATH=src:.local/upstream .venv/bin/python -m inkbench.fast_repack --moe-codec lm_mix --verify --out .local/weights_fast
./inkling generate --mode fast-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
./inkling chat --mode fast-m5 --tokens 512
./inkling agent --workdir /path/to/your/project
./inkling serve --port 8080
open evidence/index.html
```
