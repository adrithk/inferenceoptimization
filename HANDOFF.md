# Inkbench status & handoff

Updated 18 December 2026, Pacific time.

## Current status — Both Track 1 (strict pinned LAMQ ≥25%) & Track 2 (2.03× record-speed `FastModel`) completed and verified

1. **Track 1 — Strict Pinned LookAtMyQuant 8.85 GB (`exact-m5` + `v3_fork`):**
   - Achieved **+25.57% paired geometric mean (+25.00% pooled)** on all 36 held-out prompts (`22.47` vs `17.97 tok/s`, 360/360 exact, [evidence/m5/exact-m5-held.json](evidence/m5/exact-m5-held.json)), **+21.4%** over 20-minute AC soaks (`23.09` vs `19.01 tok/s`, 0 model paging), and **+26.87% geomean** (`+39.73%` reasoning) on quiet `dev[:9]` with the newly integrated zero-extra-draft `F3`/`F4` micro-forks (`v3_fork`, [evidence/m5/lamq_v3fork_and_adapter_dev9.json](evidence/m5/lamq_v3fork_and_adapter_dev9.json), **0 / 765** 200K-vocab score mismatches).
   - See [docs/m5_decode.md](docs/m5_decode.md).

2. **Track 2 — Record-Speed Local Engine (`FastModel`, `fast-serial` / `fast-m5`):**
   - Streaming-repacks the local 8.85 GB weights (read-only) into an **8.90 GB** (`9.15 GB` resident) zero-RHT Loop-Aware Lloyd-Max format (`inkling2-fast-lm-v2`: `LM3_gs128` via 256-byte `kLM3_PAIR[64]` at **95.1 GB/s** + `LM2_gs64` via 2 KB `kLM2_BYTE[256]` at **82.0 GB/s** + row-exact `half4` Q4 dense kernels + `v3_fork` + `24K` shortlist).
   - **Full 36-prompt held-out qualification** ([evidence/m5/fast_model_held36_r2.json](evidence/m5/fast_model_held36_r2.json), 72 pairs / 144 runs, 19.7 min AC, **72/72 100% exact**):
     - `fast-serial`: **30.54 tok/s** sustained pooled (**1.70×** LAMQ `serial` `17.97 tok/s`; peak **41.8 tok/s**).
     - **`fast-m5`**: **36.49 tok/s** sustained pooled (**2.03×** LAMQ `serial` `17.97 tok/s`, **1.62×** LAMQ `exact-m5` `22.47 tok/s`; **+20.04% geomean** over `fast-serial`, 95% CI `[+16.05%, +24.20%]`, **+19.92%** on 34 zero-issue pairs; reasoning **41.21**, code **36.18**, prose **33.81**; peak **56.5–63.1 tok/s**).
   - **Quiet `dev[:9]` × 3 & Long-Context (`100%` exact):**
     - `dev[:9]` ([evidence/m5/fast_model_dev9_r3.json](evidence/m5/fast_model_dev9_r3.json), 27/27 exact): `29.86 → 35.07 tok/s` (+17.92% gm, peak **59.30 tok/s** `reasoning-0`, **63.07 tok/s** settle).
     - Long-context ([evidence/m5/fast_model_long_ctx.json](evidence/m5/fast_model_long_ctx.json), 12/12 exact): **`40.06 tok/s`** at `ctx=512` (+26.83% gm) and **`38.33 tok/s`** at `ctx=1280` (+25.12% gm).
   - **Exactness & Quality** ([evidence/m5/fast_model_quality_dev9.json](evidence/m5/fast_model_quality_dev9.json)):
     - **`0.000e+00`** max 200K-vocab logit diff (`T=4` and `T=8` vs `T=1` serial); `24/24` layers verified `1.000000` pre-quant fold & bit-pack exactness.
     - **98.96% top-5 hit rate** (**99.7%** reasoning), **86.02% top-1 agreement** (**91.7%** reasoning), **0.1263 nats** mean KL vs pinned 8.85 GB LookAtMyQuant across 1,152 `dev[:9]` next-token distributions.
   - See [docs/fast_model.md](docs/fast_model.md).

3. **Zero-Overhead Drafter Distillation (`src/inkbench/drafter_tune.py` + `--drafter-adapter`):**
   - Complete MLX distillation pipeline (`collect` → `train` `--head-only` or `--train-3layers` with differentiable GQA SDPA → `apply_adapter` with load-time LoRA merging and 8-bit RNN head quantization) on 30 strictly disjoint prompts.
   - Controlled ablation showed 30-prompt hard-label adaptation overfit slightly vs the official multi-million-token `default` drafter on unseen `dev[:9]` (`+23.32%` vs `+26.87%`), so stock `default` remains the default while `--drafter-adapter` is available for larger domain corpora.

4. **Test Suite:** `INK_METAL_TEST=1 scripts/test.sh` passes **161 / 161** tests (including `MetalKernelExactness` for `Q4` dense and mixed `LM2`/`LM3` `c1..c8`, `v3_fork` unit tests, CLI/engine fail-closed checks, and 30-prompt disjointness tests).

## Quick checks

```sh
INK_METAL_TEST=1 scripts/test.sh
./inkling generate --mode exact-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
PYTHONPATH=src:.local/upstream .venv/bin/python -m inkbench.fast_repack --moe-codec lm_mix --verify --out .local/weights_fast
./inkling generate --mode fast-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
./inkling chat --mode fast-m5 --tokens 512
open evidence/index.html
```
