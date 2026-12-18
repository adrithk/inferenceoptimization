# Inkbench status & handoff

Updated 18 December 2026, Pacific time.

## Current status — ≥25% goal achieved on held-out suite

`exact-m5` ([src/inkbench/m5_decode.py](src/inkbench/m5_decode.py)) + the upgraded exact verifier ([src/inkbench/invariant.py](src/inkbench/invariant.py), [src/inkbench/exact.py](src/inkbench/exact.py)) achieved **+25.57% paired geometric mean (+25.00% pooled)** single-stream decode throughput across all **36 held-out prompts** (180 pairs / 360 runs over 80.9 continuous minutes on AC, **360/360 100% exact greedy parity** with `serial`) while preserving the pinned 8.9 GB packed weights, 32-token prefill chunks, and FP16 KV caches.

See [docs/m5_decode.md](docs/m5_decode.md) for the complete technical writeup, kernel ablations, negative findings, and sanitized evidence links.

### Verified results snapshot

- **36-prompt held-out qualification** ([evidence/m5/exact-m5-held.json](evidence/m5/exact-m5-held.json)):
  - **All 180 pairs (36 prompts, 360/360 exact, 0 swap growth):** `serial` 17.97 → `exact-m5` **22.47 tok/s** (**+25.00% pooled / +25.57% geomean**, 95% CI `[+24.05%, +27.12%]`; `reasoning` +41.36%, `code` +20.86%, `prose` +15.88%).
  - **172 resident pairs (0 model paging / swap growth on both arms):** **+24.92% pooled / +25.41% geomean**, 95% CI `[+23.83%, +26.90%]`.
  - **78 strict zero-global-issue pairs (`inkbench.analysis.summarize()`):** **+24.99% pooled / +25.52% geomean**, 95% CI `[+23.98%, +27.06%]`, MDE 1.78%.
  - *Caveat preserved transparently:* `./inkling benchmark --suite held` still aborts on any single macOS background `pageout` (`bench.py` gate left untouched); uninterrupted held-out capture preserved full per-trial host & process-residency telemetry.
- **Quiet-machine `dev[:9]` 3-way comparison** ([evidence/m5/exact-m5-dev9.json](evidence/m5/exact-m5-dev9.json), 54/54 exact):
  - `serial` **21.22 tok/s** → upgraded `exact-upstream` **25.11 tok/s (+18.4%)** → `exact-m5` **26.93 tok/s (+26.9% vs `serial`, +7.3% vs `exact-upstream`)**.
- **Long contexts (`dev[:3]`, 128 tokens, 100% exact):** **+36.2%** at `ctx=512` and **+43.5%** at `ctx=1280`.
- **Three matched 20-minute AC soaks** (with pre-load cooldown fix in [src/inkbench/limits.py](src/inkbench/limits.py)):
  - `serial` ([soak-ac-serial-v2.json](evidence/m5/soak-ac-serial-v2.json)): **19.01 tok/s** (88 reqs, 80 clean, 1 model paging, left `nominal` at 130.9 s).
  - `exact-upstream` ([soak-ac-exact-upstream.json](evidence/m5/soak-ac-exact-upstream.json)): **21.11 tok/s** (+11.0%, 97 reqs, 63 clean, 3 model paging, left `nominal` at 92.8 s).
  - **`exact-m5`** ([soak-ac-exact-m5.json](evidence/m5/soak-ac-exact-m5.json)): **23.09 tok/s** (**+21.4% vs `serial`, +9.4% vs `exact-upstream`**, 106 reqs, 64 clean, **0 model paging**, left `nominal` at 159.2 s, 106/106 exact).
- **200K-vocab bit-exact raw score parity:** **0 / 2,295** mismatches at `ctx=0` ([exact-m5-parity.jsonl](evidence/m5/exact-m5-parity.jsonl)) and **0 / 126** mismatches at `ctx=1280` across the sliding-window + split-K boundary ([exact-m5-parity-1280.jsonl](evidence/m5/exact-m5-parity-1280.jsonl)).
- **Unit + Metal test suite:** `INK_METAL_TEST=1 scripts/test.sh` passes **126 / 126** tests.

## What's left / future directions (beyond exact packed weights)

Within the strict exact packed-weight + fixed-drafter constraint, `exact-m5` is close to the 8-core M5 silicon ceiling: 68.8% of GPU time is periodic MoE, which is 100% bound by the 8-core unified LSU scalar-load issue rate (~126B 12-bit `half` LUT lookups/sec), and drafting is already down to `2.1%–2.6%` of GPU time. Pushing significantly beyond `+25%–30%` would require relaxing one of those upstream constraints:

1. **Higher-acceptance drafter:** A better-distilled drafter (especially on prose and multi-step `s >= 3` calibration) directly increases committed tokens per round without changing verifier cost.
2. **Non-LUT / ALU-unpackable quantization format:** Replacing random 12-bit LUT lookups with register-ALU dequantization (e.g. direct bitfield affine/FP4 unpacking) would lift MoE off the 32 GB/s LSU scalar-load wall toward the M5's 112.5 GB/s DRAM bandwidth.

## Quick checks

```sh
INK_METAL_TEST=1 scripts/test.sh
./inkling generate --mode exact-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
./inkling chat --mode exact-m5 --tokens 512
open evidence/index.html
```
