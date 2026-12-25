# Inkbench

**How fast can one stream of Inkling 2 Mini run on a fanless 16 GB M5 MacBook Air while preserving the serial decoder’s output?**

Inkbench is a local inference and measurement project for the 8-core Apple M5 GPU. It uses [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) for packed weights, model execution and the reference decoder. The project adds a machine-calibrated scheduler, speculative replay, routing diagnostics, controlled Metal experiments and a side-by-side replay interface.

The target is a **25% sustained decoding improvement** over the strongest tested exact-compatible baseline on this Mac. This is a research goal. A faster individual GPU kernel does not establish a faster model.

## Current results

| Question | Evidence on the 8-core M5 Air |
| --- | --- |
| **How fast is the zero-RHT `FastModel` (`fast-m5`)?** | **~55 tok/s interactive (`55.20 tok/s` nominal mean, `62.25 tok/s` held-out peak, `68.30 tok/s` settle, up to `75.6 tok/s` live tool-calling — ~2.6×–3.1× over the ~21.2 tok/s starting baseline)** with Phase 3 `inkling2-fast-lm-v3` (**8.82 GB**, smaller than LAMQ's 8.85 GB; [fast_model_p3_held36_r2.json](evidence/m5/fast_model_p3_held36_r2.json), 72 pairs, **72/72 exact**, 53/72 clean). Across a continuous 19.5-minute fanless thermal soak (36 held-out prompts): `17.97` (`serial`) → **`31.01 tok/s`** (`fast-serial`) → **`36.61 tok/s`** (`fast-m5`, **2.04×** LAMQ `serial`, **+18.98% geomean** over `fast-serial`, 95% CI `[+16.73%, +21.31%]`; reasoning **41.97**, code **37.14**, prose **33.49**). v3 keeps the Loop-Aware `LM2_gs64 + LM3_gs128` MoE and adds `Q4_gs128` `half4`-FMA dense, a tiered `lm_head` with fused argmax, zero-copy speculative conv, a 12,800-row dynamic shortlist, dual-branch trees and a thermal-adaptive verify curve. Retains **98.87% top-5** (**85.94%** top-1, `0.1272 nats` KL) vs LookAtMyQuant with **`0.000e+00`** `T=4`/`T=8` logit diff, **111/111** exact pairs. Phase 2 (`v2`, 8.90 GB): `36.49 tok/s`, 2.03×. See [docs/fast_model.md](docs/fast_model.md). |
| **Did `exact-m5` hit the ≥25% goal on pinned LAMQ?** | **Yes — on the 36-prompt held-out suite** ([exact-m5-held.json](evidence/m5/exact-m5-held.json), 360 runs over 80.9 continuous AC minutes, 360/360 100% exact): **+25.57% paired geometric mean / +25.00% pooled** (`22.47` vs `17.97 tok/s`, 95% CI `[+24.05%, +27.12%]`; reasoning +41.4%, code +20.9%, prose +15.9%). Strict 78 zero-issue pairs match at **+25.52% geomean**. Adding zero-extra-draft `v3_fork` (`F3`/`F4` micro-forks) reached **+26.87% geomean** on quiet `dev[:9]` ([lamq_v3fork_and_adapter_dev9.json](evidence/m5/lamq_v3fork_and_adapter_dev9.json)) with **0 / 765** 200K-vocab score mismatches. |
| How does it hold up over a 20-min AC soak? | Matched 20-minute AC soaks with pre-load cooldown ([docs/m5_decode.md](docs/m5_decode.md#matched-20-minute-ac-soaks)): `serial` **19.01 tok/s** (88 reqs, 80 clean), upgraded `exact-upstream` **21.11 tok/s** (+11.0%, 97 reqs), and **`exact-m5` 23.09 tok/s (+21.4% vs serial, +9.4% vs exact-upstream, 106 reqs, 64 clean, 0 model paging, 106/106 exact)**. |
| What about `dev[:9]` and long contexts? | Quiet-machine `dev[:9]` ([exact-m5-dev9.json](evidence/m5/exact-m5-dev9.json)): **+26.9%** over `serial` (**26.93 vs 21.22 tok/s**, **+7.3%** over upgraded `exact-upstream`, 54/54 exact). Long contexts (`dev[:3]`): **+36.2%** at `ctx=512` and **+43.5%** at `ctx=1280` (100% exact). |
| Does speculative decoding match bit-for-bit? | [Native speculation diverged](docs/results.md#which-part-of-speculation-changed-the-token) on long responses. The upgraded [exact verifier](docs/exact.md) and `exact-m5` matched **0 / 2,421** unequal 200,058-vocab raw score rows across `ctx=0` ([exact-m5-parity.jsonl](evidence/m5/exact-m5-parity.jsonl)) and `ctx=1280` across the sliding-window + split-K boundary ([exact-m5-parity-1280.jsonl](evidence/m5/exact-m5-parity-1280.jsonl)). |
| What bounds further speedups? | Periodic MoE consumes **68.8% of GPU time** and is 100% bound by the 8-core M5's unified LSU random 12-bit `half` LUT issue rate (~126B lookups/sec, ~32 GB/s effective weight rate vs 112.5 GB/s DRAM). See [docs/m5_decode.md](docs/m5_decode.md). |
| How much context fits? | [Serial tests](docs/limits.md) reached 8,192 input tokens without model paging or swap growth. At 16,384 the process paged. |

**Two recommended exact-parity modes on the 8-core M5 Air:**
- **`exact-m5`** (strictly bit-exact to pinned 8.85 GB LookAtMyQuant weights, **+25.6%–26.9%**): see [docs/m5_decode.md](docs/m5_decode.md).
- **`fast-m5`** (repacked 8.82 GB zero-RHT `inkling2-fast-lm-v3` engine, bit-exact to `fast-serial`, **~55 tok/s interactive / 62–75 tok/s bursts**, `36.61 tok/s` 20-min fanless soak = **2.04×**): see [docs/fast_model.md](docs/fast_model.md).

## Get started

Use Apple Silicon macOS, Python 3.12, Git and [uv](https://docs.astral.sh/uv/). Metal access is required for inference. Run from the repository root. Setup fetches a pinned runtime and approximately 9.2 GB of public model files, including two drafters. It verifies their hashes and omits vision weights.

```sh
scripts/bootstrap.sh
./inkling status
INK_METAL_TEST=1 scripts/test.sh
./inkling generate --mode serial --prompt "Why does a soap bubble show colors?"
./inkling generate --mode exact-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
# Optional one-time local repack (8.82 GB inkling2-fast-lm-v3) for ~55 tok/s interactive (62-75 tok/s bursts) / 2.04x 20-min soak:
PYTHONPATH=src:.local/upstream .venv/bin/python -m inkbench.fast_repack --moe-codec lm_mix --verify --out .local/weights_fast
./inkling generate --mode fast-m5 --tokens 512 --prompt "Explain the Euclidean algorithm."
```

## Use as a local coding agent

Inkling-2-Mini has native tool-calling tokens built into its chat template (`<|content_invoke_tool_json|>`). Two commands expose `fast-m5` (auto-selected when `.local/weights_fast` exists, otherwise `exact-m5`) as a local coding agent on your Mac:

1. **Built-in terminal coding agent (`./inkling agent`)** — works in any project directory with workspace-confined tools (`list_files`, `read_file`, `grep_search`, `edit_file`, `write_file`, `run_command`), colored diff previews, and interactive approval prompts:
   ```sh
   ./inkling agent --workdir /path/to/your/project
   # Optional one-shot task or symlink so `inkling` works from any folder:
   ln -sf "$(pwd)/inkling" ~/.local/bin/inkling
   inkling agent --prompt "Find and fix the failing unit test"
   ```
   Use `--effort none|low|medium|high` (default `low`), `--show-thinking`, `--yes` (auto-approve edits/commands), and in-session commands `/clear`, `/effort`, `/thinking`, `/yes`, `/quit`.

2. **OpenAI-compatible local API server (`./inkling serve`)** — keeps the model hot in RAM and translates OpenAI `tools`, streaming SSE `tool_calls`, and `reasoning_content` for **Cline, Roo Code, OpenCode, Aider, Continue.dev**, or any OpenAI SDK:
   ```sh
   ./inkling serve --port 8080
   # Point your coding client to:
   #   Base URL: http://127.0.0.1:8080/v1
   #   API Key:  local
   #   Model:    inkling-2-mini
   ```

With FastModel weights, both commands reuse prefilled KV across turns: each agent step or client request prefills only the messages it adds (the server reports them as `usage.prompt_tokens_details.cached_tokens`). On M5-class GPUs they also prefill in 128-token chunks on the GPU neural accelerators, about 2.3x the 32-token path. Snapshots that would exceed the memory budget go to a private temporary file instead of RAM. `--chunk 32` restores the benchmark prefill path. The agent runs up to 64 tool steps per request (`--max-steps 0` removes the limit). Agent replies have no fixed token cap: each step may generate until the prompt plus reply fill a 10,240-token window (`--max-context` changes it; larger windows use more RAM, and `--tokens N` or `/tokens N` restores a fixed cap).

For a resident session with serial decoding, use `./inkling chat --drafter none --tokens 512`. This is the reference path for exact greedy output. Type `/clear` to start over or `/quit` to exit.

Use `./inkling chat --mode exact-m5 --tokens 512` for the M5-Air-calibrated pipelined exact decoder (compiled 16K-shortlist linear chain + wide direct-L1 exact verifier), `--mode exact-linear4` for a fixed four-position verification block, or `--mode exact-upstream` for adaptive EAGLE-2 trees and suffix copying.

For the speculative interactive path with an explicit answer prefix, try the following. This can change both the generation and the output length.

```sh
./inkling generate --mode linear4 --chunk 32 --direct --tokens 512 --prompt "Explain how black holes work."
```

By default the terminal displays only the answer. Thinking and formatting tokens still count toward the generation limit. The optional `--direct` flag starts the model in its answer channel. This changes the prompt and can change answer quality. It is available in `chat` and in `generate` without context padding. A limit warning means the response may be incomplete.

TTFT measures time from the start of inference to the first generated token, including control tokens. First answer measures time until visible text. Both exclude model loading. Interactive tok/s counts all decode tokens after the first chunk. Local event logs retain the prompt and all generated IDs, including hidden sections. Keep these files private.

Use `scripts/first_light.sh` for the first bounded pilot. It checks files, tests the speculative loop, probes memory, compares outputs and records traces under `runs/`. The local wrapper uses offline mode for inference. Use `.venv/bin/python scripts/fetch.py` to resume an interrupted transfer.

Use `./inkling chat --direct --tokens 512` for a resident session with the same speculative defaults.

## Explore the measurements

Open [evidence/index.html](evidence/index.html) locally in a browser. The self-contained report needs no model files or web connection.

- **Verifier** lets you inspect 169 paired kernel comparisons. Try Attention with an eight-position tree and 4,096 cached keys. Select a line to see both measurements from that pair.
- **Scheduler** lets you step through all 381 development prefixes. Switch between code, reasoning and prose to compare draft confidence, committed tokens and estimated costs.
- The remaining views cover round timings, token parity, cache experiments and GPU work.

```sh
open evidence/index.html
```

## Why this might work

Inkling routes each token to eight experts per layer and visits 24 physical layers 48 times. Checking more draft tokens together can save memory reads, but verifying discarded branches still costs time. The upstream [scheduler](https://github.com/ShinMegamiBoson/lookatmyquant/blob/baf698cb094bc18e941d5726ae1f46e3ac9b898c/runtime_mlx/inkling_codec.py#L96-L162) interpolates between two latency tables up to a context of 700. Inkbench tests whether measuring real round costs at longer contexts improves the choice between a single step, a chain and a branching tree.

The second question is hardware-specific. The [grouped expert kernel](https://github.com/ShinMegamiBoson/lookatmyquant/blob/baf698cb094bc18e941d5726ae1f46e3ac9b898c/runtime_mlx/inkling/fast_kernels.py#L3471-L3503) processes up to four assignments to one expert together. The fifth assignment creates another work unit. Does counting these units predict verification costs better than counting distinct experts?

In the [cross-prompt timing test](docs/results.md#does-it-transfer-to-other-prompts), adding work units to a model of round duration cut prediction error by **29.5% for linear 4 and 24.0% for upstream** across 300 scored rounds. These counts come from completed verification. Using them in a live scheduler will require an estimate available earlier.

## Experiments

- [Zero-RHT `FastModel` (`fast-serial` / `fast-m5`)](docs/fast_model.md) documents the Phase 3 8.82 GB `inkling2-fast-lm-v3` repacker (Loop-Aware `LM2_gs64 + LM3_gs128` MoE, `Q4_gs128` `half4`-FMA dense, tiered `lm_head` + fused argmax), 2.04× held-out speedup (`36.61` vs `17.97 tok/s`), the fanless-Air `v2` / `v3-q3` / `v3` thermal and quality ablation, Phase 2 `v2` (8.90 GB, 2.03×) results, and `drafter_tune.py` distillation findings.
- [`exact-m5` decoder, hardware ceiling & held-out qualification](docs/m5_decode.md) documents the LSU scalar-load ceiling, `c8` + direct-L1 periodic MoE kernels, compiled 16K-shortlist linear + `v3_fork` micro-fork decoder, 2,421-row bit-exact parity, 36-prompt held-out qualification (+25.57% geomean), and 3-way 20-minute AC soaks.
- [Resident baseline and profiling](docs/baseline.md) describes the two-drafter screen, command-buffer timeline and operator measurements.
- [Benchmark protocol and commands](docs/experiments.md) covers warmup, paired comparisons, calibration, counterfactual replay, exclusions and the demo.
- [Metal experiments](evidence/) contains the raw timings and an interactive report. Open `evidence/index.html` locally or run `./inkling demo`.
- [LookAtMyQuant compiler](https://lookatmyquant.com/compiler/) explains the quantization approach. [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini), the [8.9 GB build](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB), and [DSpark drafters](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter) are upstream artifacts.
- Prior work includes [EcoSpec](https://arxiv.org/abs/2607.12696), [EVICT](https://arxiv.org/abs/2605.00342) and [Thinking Machines on reproducible decoding](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).

## Results so far

**Draft-head construction now needs 93% less peak additional MLX memory** for the default drafter. The [tiled builder](docs/memory.md) reduced this allocation from 1,281 MB to 86 MB. Both supported drafters produced byte-identical proposal heads.

**The same 16 experts cost about 40% more when their assignments crossed a four-route boundary.** On layer 0 of the real mixed-format model, changing the split from 4/4 to 3/5 raised median gate/up projection time from 0.736 to 1.041 ms. All four dispatch geometries preserved the output bits. The best retile saved less than 1% in each test. [Experiment design and data](docs/packed.md) explain what this means for speculative decoding.

The [first full-model correctness check](evidence/pilot.json) found a mismatch at token 22 for default speculative decoding. Linear widths 3 and 4 matched all 32 reference tokens on this prompt. System paging disqualified pilot timings.

## Early measurements

The December 12 microbenchmarks used MLX 0.32.4 on the base M5 with 8 GPU cores. A 256 MiB GPU copy reached **112.8 GB/s** median logical read plus write throughput. In a synthetic 4-bit projection at group width four, changing 16 experts from four assignments each to alternating three and five raised median time from **1.057 to 1.172 ms**. These runs used generated inputs and affine weights. The full model uses mixed formats. The pinned Python environment uses MLX 0.32.5, so treat the early results as separate experiments.

## Attribution

The upstream runtime is MIT-licensed by Shin Megami Boson. See [UPSTREAM-LICENSE](UPSTREAM-LICENSE). Model weights and drafters remain at their original sources under their respective terms. This repository contains code, artifact identifiers, checksums and selected experiment data. Local model files, prompts used in personal sessions, and raw generation logs are excluded from Git.
