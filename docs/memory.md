# Building the draft head in 2,048-row tiles

The draft model needs a compact matrix to propose tokens. [Upstream’s builder](https://github.com/ShinMegamiBoson/lookatmyquant/blob/baf698cb094bc18e941d5726ae1f46e3ac9b898c/runtime_mlx/inkling/model.py#L1564-L1625) first expands the full target vocabulary into FP16. That temporary alone takes roughly 922 MB. Rotation and quantization add more buffers at the point when the rest of the model can already be resident.

[Inkbench’s builder](../src/inkbench/shortlist.py) reuses the original packed buffers. For each tile, it advances the packed code and scale offsets and resets the output offset to zero. It decodes only tiles containing selected rows, gathers those rows in vocabulary-bucket order, applies the original rotation and quantization and evaluates each tile before moving on. The completed proposal head goes into the runtime’s usual cache. The target still scores the full vocabulary.

## Measured memory

| Drafter | Rows | Upstream | Tiled | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Default | 32,768 | 1,281 MB | 86 MB | 93.3% |
| Specialist | 125,037 | 1,660 MB | 325 MB | 80.4% |

[Raw results with SHA-256 digests](../evidence/shortlist.json) include both builders. All codes, scales, biases and token mappings matched byte for byte for both drafters. Each number is the peak additional MLX allocation above the resident packed head, in decimal MB, from a standalone check. It includes the completed proposal head. System memory, the rest of the model and decoding speed are separate measurements. The smaller tiles incur extra dispatches. In this single run the default builder took 188 ms tiled versus 80 ms upstream. Setup timing is sensitive to compilation and run order.

```sh
./inkling shortlist > runs/shortlist.json
./inkling pilot --chunk 32 --context 128 --tokens 32 --out runs/check-32
```

Use `--stock-head` with generate or benchmark to restore upstream lazy construction. Both arms in a benchmark share the same builder. Use `--drafter none` for serial-only generation if the proposal head is unnecessary.

## Full-model check

[The pilot](../evidence/pilot.json) used the default drafter on the 8-core M5 with 16 GB. It ran the first development coding prompt at 128 context tokens, with 32-token prefill chunks and a 32-token generation cap. Linear widths 3 and 4 matched the serial sequence. Default EAGLE-2 diverged at zero-based index 21. Disabling suffix copies or capping them at eight positions did not prevent it. Serial replay put the top two softcapped logits about 0.184 apart. This identifies where to investigate and does not establish the cause. The five injected draft tests also passed on a separate, shorter continuation.

The model load coincided with about 1.2 GB of system swap growth. No additional swapouts appeared in the five speculative runs, though two saw pageouts. The pilot includes cold paths and instrumentation and cannot establish a speedup. Always hold the prefill chunk size fixed within a comparison. Even serial output changed between the 32- and 64-token prefill experiments.
