# Native Tekken tokenization for Nemotron 3.5 Lightning

Track `opt-nemotron`. Team lead @Microck. Model `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

Five interleaved runs on 16 pinned CPUs raised throughput from 4,312,866.0 to 220,572,093.8 text-tokens/s (51.143×) on 100,000 pinned FineWeb-Edu documents and 104,641,092 tokens. The median launch spent 0.474 s in the clock against 24.263 s for stock Hugging Face, and 22.6 s against 46.5 s from launch to exit. Measured commit `12c40c903097d7ee8942f56f2e3fb255a0012dcc`.

## Implementation

Nemotron 3.5 Lightning ships Tekken's byte-level BPE, with the same 269,443 merges as Mistral Small 4, inside a PreTrainedTokenizerFast envelope that adds ChatML, reasoning and tool markers. Six of its 1,000 added tokens are not special: <think>, </think>, <tool_call>, </tool_call>, <tool_response> and </tool_response>. They must split ordinary text exactly as Hugging Face does. The native path accepts the envelope only after it proves that added_tokens_decoder and special_tokens_map.json repeat tokenizer.json, so transformers adds or changes no token. Any other layout uses Hugging Face.

The split pattern needs Unicode letter, mark, number and space classes. scripts/build-tekken-unicode.py generates them from the regex engine of tokenizers 0.23.1 and compiles them into the library. The encoder uses that table only when the installed tokenizers is exactly 0.23.1, and otherwise classifies each Unicode page through Hugging Face as it meets it. Running the script with --check regenerates the table and compares it with the committed file.

Each launch builds its vocabulary and merge tables from the supplied tokenizer.json. Merge ranks sit inline in packed 8-byte pair slots, byte pairs use a direct 256×256 rank table, merges resolve on up to eight threads while the whole-token tables are built, and ASCII lowercase runs advance eight bytes at a time. The tables are ready before Parquet decoding ends, so encoding starts at once.

## Rebuild the shipped library

The checkout ships tekken-cpu-x86_64.so (75,672 bytes), SHA-256 565379df11cd36336162372e4ed5c466fa86fce9237d48bf32c4ed4218258bba. From the repository root, run the command below with GCC 11.4.0 and GNU ld.bfd 2.38 (Ubuntu binutils). The script sets -march=x86-64 and -mtune=generic. The rebuild from committed sources produced the same SHA-256. The binary holds executable code, compiler constants and the Unicode class table generated from tokenizers 0.23.1. Vocabulary, merge ranks and worker caches are allocated in memory at runtime. Loading the packaged encoder writes no files and starts no compiler. If it cannot load, the tokenizer compiles the same sources in a temporary directory. If native encoding is unavailable or the tokenizer layout is unsupported, Halo uses the installed Hugging Face tokenizer.

```sh
sh scripts/build-tekken-cpu.sh
```

## Verification

Every token ID, mask and row boundary matched Hugging Face on the pinned corpus (100,000 rows, 104,641,092 tokens) and on 10,661 adversarial rows (59,199 tokens) in the public image, and 19 focused tests passed. All 12 comparison recordings and 4 cold-rehearsal recordings had OMP_NUM_THREADS and RAYON_NUM_THREADS unset. A cold rehearsal of the declared command, head and base alternating, measured 0.666/21.942/0.424/22.153 s in the clock.

[Official result](artifacts/result.json) · [Cold rehearsal](artifacts/cold-rehearsal.json) · [Thread settings](artifacts/thread-environment.json) · [Stage timings](artifacts/tokenization-diagnostic.json)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5
```

## Platforms used

Modal ran the CPU16 comparison and the cold rehearsal in the public Halo Hopper 1.3.0 image. Both requested H100!, and nvidia-smi on each worker reported NVIDIA H100 80GB HBM3. Both sides of the comparison ran in one allocation. The tokenizer ran on host CPUs. CPU-only Modal containers checked Hugging Face parity and timed the stages of the clock. Single-thread encoder benchmarks screened variants.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
