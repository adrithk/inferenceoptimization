# Inkbench

**How fast can one stream of Inkling 2 Mini run on a fanless 16 GB M5 MacBook Air while preserving the serial decoder’s output?**

Inkbench is a local inference and measurement project for the 8-core Apple M5 GPU. It uses [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) for packed weights, model execution and the reference decoder. The project adds a machine-calibrated scheduler, speculative replay, routing diagnostics, controlled Metal experiments and a side-by-side replay interface.

The target is a **25% sustained decoding improvement** over the strongest tested exact-compatible baseline on this Mac. This is a research goal. A faster individual GPU kernel does not establish a faster model.

**[Run the exact verifier](docs/exact.md)** · `exact-linear4` and `exact-upstream` now work in chat, generation and paired benchmarks. On three development prompts both modes matched the serial token IDs and all **1,530 committed score rows** across six 256-token streams. The checks ran on battery with paging, so they establish correctness on those streams only.

**[M5 baseline and GPU profile](docs/results.md)** · All 84 trials at 32 tokens reproduced serial output. At 128 tokens, only 8 of 36 speculative trials matched in the separate plugged-in test. Every unmodified speculative mode diverged on the 256-token replay. No sustained speedup has qualified.

**[Exact serial baseline on AC](docs/results.md#how-stable-is-the-exact-serial-baseline)** · Three clean 256-token replays of one prompt reached **20.88 decode tokens/s** with the model resident. Median time to the first token was **0.258 seconds**. Seven qualifying pairs of shorter serial requests had a median within-pair difference of 0.35%.

**[Why the same prefix produced different tokens](docs/results.md#which-part-of-speculation-changed-the-token)** · Replaying the failing round one token at a time still produced the speculative answer. Restoring the serial attention cache changed the winner back on both tested mismatches. The first numerical differences appeared before any rejected proposal.

**[Context limits](docs/limits.md)** · With the serial model resident, contexts through **8,192 tokens** fit with no model paging or swap growth. At 16,384 the model process itself paged. Decode speed was 22.15 tok/s at 512, about 21.1 at 4,096, 17.1 at 8,192 and 14.3 at 16,384. System pageouts from other applications occurred even while the model sat idle, so only 512 and 2,048 passed the strict timing gate. Prefill runs at about 97 tokens/s with 32-token chunks.

**[Sustained speed](docs/limits.md#sustained-throughput)** · A 20-minute serial soak on battery kept all 50 requests exact. Decoding ran at 21.4 tok/s for the first 90 seconds, then fell to about 17 tok/s once the fanless Air left nominal thermals. The 20.88 tok/s baseline is a cool-machine figure. A 25% gain over the warm rate would be about 21.3–22 tok/s, pending an AC soak.

**[Batch-invariant kernels](docs/limits.md#batch-invariant-kernels)** · A single token and a verification block take different Metal kernels for experts, SwiGLU, dense projections and the head. Running each block through the single-token configuration in one dispatch per kernel reproduced one-row bits on real packed layers in all 40 expert cases and all 35 dense and head cases. The lookup-table dense stages and the head cost about as much as the native batched kernels. The evolved dense stages slowed at six and eight tokens, so they now run in exact token pairs, which have not been timed at kernel level. The first expert version cost as much as separate one-row calls, because each slot reread its expert. A grouped version decodes each expert once for up to four routes. It uses the single-token arithmetic for NVFP4, the one format whose grouped helper summed in half precision. It matched one-row bits in all 40 cases at 0.94–1.03× the native grouped kernel's time.

**[Exactness on more prompts, and its price](docs/limits.md#parity-on-the-development-prompts)** · On the code, reasoning and prose development prompts, both speculative decoders now reproduce the serial decoder exactly: every token and all 255 score rows on all six streams. That takes one-dispatch single-token dense, expert and head kernels, one-row router products, message gates and attention, and a chunked QKV input rotation for blocks of 13 or more tokens. With the [row-exact grouped expert kernel](docs/limits.md#with-the-row-exact-grouped-expert-kernel), the exact set costs 1.05–1.06× native round time. Exact linear 4 ran at 1.01× interleaved serial in a warm, paging session. Native speculation advances only 2.2–2.3 tokens per round on these responses, so more tokens per round, not cheaper exactness, now limits the speedup.

**[Recovering the exact scores](docs/results.md#full-stream-parity)** · A diagnostic that runs selected operations one row at a time restored all 256 tokens and all 255 decode score vectors in both linear and tree decoding on the same prompt. That gives us a correctness reference for future kernels. The controls are expensive and stay out of normal inference.

## Explore the measurements

Open [evidence/index.html](evidence/index.html) locally in a browser. The self-contained report includes a round-by-round scatterplot, the first mismatching token for each decoder, a cache experiment, serial repeatability, per-stream score comparisons and the GPU breakdown. Choose a workload or use the arrow keys over the plot to inspect individual rounds. No model files or web connection are needed.

```sh
open evidence/index.html
```

## Why this might work

Inkling routes each token to eight experts per layer and visits 24 physical layers 48 times. Checking more draft tokens together can save memory reads, but verifying discarded branches still costs time. The upstream [scheduler](https://github.com/ShinMegamiBoson/lookatmyquant/blob/baf698cb094bc18e941d5726ae1f46e3ac9b898c/runtime_mlx/inkling_codec.py#L96-L162) interpolates between two latency tables up to a context of 700. Inkbench tests whether measuring real round costs at longer contexts improves the choice between a single step, a chain and a branching tree.

The second question is hardware-specific. The [grouped expert kernel](https://github.com/ShinMegamiBoson/lookatmyquant/blob/baf698cb094bc18e941d5726ae1f46e3ac9b898c/runtime_mlx/inkling/fast_kernels.py#L3471-L3503) processes up to four assignments to one expert together. The fifth assignment creates another work unit. Does counting these units predict verification costs better than counting distinct experts?

In the [cross-prompt timing test](docs/results.md#does-it-transfer-to-other-prompts), adding work units to a model of round duration cut prediction error by **29.5% for linear 4 and 24.0% for upstream** across 300 scored rounds. These counts come from completed verification. Using them in a live scheduler will require an estimate available earlier.

**[What a scheduler could recover](docs/scheduling.md)** · Across 2,964 projected actions on three development prompts, perfect knowledge of future matches gave a modeled 22.2% gain over each prompt’s best fixed or capped adaptive policy. Choosing with draft confidence and block shape recovered 1.9%. The machine was paging on battery. These are conditional projections.

## Get started

Use Apple Silicon macOS, Python 3.12, Git and [uv](https://docs.astral.sh/uv/). Metal access is required for inference. Run from the repository root. Setup fetches a pinned runtime and approximately 9.2 GB of public model files, including two drafters. It verifies their hashes and omits vision weights.

```sh
scripts/bootstrap.sh
./inkling status
INK_METAL_TEST=1 scripts/test.sh
./inkling generate --mode serial --prompt "Why does a soap bubble show colors?"
./inkling generate --mode exact-upstream --tokens 512 --prompt "Explain the Euclidean algorithm."
```

For a resident session with serial decoding, use `./inkling chat --drafter none --tokens 512`. This is the reference path for exact greedy output. Type `/clear` to start over or `/quit` to exit.

Use `./inkling chat --mode exact-linear4 --tokens 512` for a fixed four-position verification block or `--mode exact-upstream` for adaptive trees and suffix copying.

For the speculative interactive path with an explicit answer prefix, try the following. This can change both the generation and the output length.

```sh
./inkling generate --mode linear4 --chunk 32 --direct --tokens 512 --prompt "Explain how black holes work."
```

By default the terminal displays only the answer. Thinking and formatting tokens still count toward the generation limit. The optional `--direct` flag starts the model in its answer channel. This changes the prompt and can change answer quality. It is available in `chat` and in `generate` without context padding. A limit warning means the response may be incomplete.

TTFT measures time from the start of inference to the first generated token, including control tokens. First answer measures time until visible text. Both exclude model loading. Interactive tok/s counts all decode tokens after the first chunk. Local event logs retain the prompt and all generated IDs, including hidden sections. Keep these files private.

Use `scripts/first_light.sh` for the first bounded pilot. It checks files, tests the speculative loop, probes memory, compares outputs and records traces under `runs/`. The local wrapper uses offline mode for inference. Use `.venv/bin/python scripts/fetch.py` to resume an interrupted transfer.

Use `./inkling chat --direct --tokens 512` for a resident session with the same speculative defaults.

## Experiments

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
