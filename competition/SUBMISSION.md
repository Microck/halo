# Native Tekken tokenization for Nemotron 3.5 Lightning on 16 CPUs

Track: opt-nemotron. Category: tokenization. Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. Team lead: @Microck. Submission branch: `opt/nemotron-native-tokenization`.

On the 100,000 pinned FineWeb-Edu documents, throughput rose from 4,378,796.5 to 169,677,291.6 text-tokens/s (38.750×), the lower of two same-host pairs. The median launch spent 0.617 s in the clock against 23.897 s for stock, and 18.6 s against 41.7 s from launch to exit. In the same container, the previous release (951c2ebc) measured 33.794× and 35.162× against stock, so this release is 14.7% and 12.8% faster (38.750× and 39.653×). The previous release measured 59.058× on a Modal H100; head rates vary by host, and both sides of each pair ran in one container. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks. All 52 recorded launches, comparison and cold, had OMP_NUM_THREADS and RAYON_NUM_THREADS unset. [Official result](artifacts/result.json) · [Pairs](artifacts/paired-runs.json) · [Environments](artifacts/env-audit.json)

## What changed

The Tekken encoder of the previous release builds its tables from the supplied tokenizer at every launch, resolves pieces of up to 16 bytes in one probe of a short or medium table, and has a scalar path for ASCII text. This release adds two things.

First, a new pre-tokenizer splits ASCII text 64 bytes at a time. SSE2 compares turn each window into bit masks of letters, lowercase letters, digits, spaces, newlines and the remaining bytes, and a few shifts and ANDs of those masks mark every byte where Tekken's split pattern starts a piece. Tekken's pattern has no contraction suffixes and takes each digit as its own piece, so every digit starts a piece. A window keeps only starts that later bytes cannot change: a run of spaces or punctuation that reaches the end of the window is cut at its first byte and finished in the next window. A window with a non-ASCII byte in its first 12 bytes goes to the existing scalar path. Pieces then go out in batches of 128. The encoder hashes each piece and prefetches its table slot, probes all of them, prefetches the worker-cache slots of the pieces that need merging, and only then writes token IDs in input order. Both follow the team's GPT-OSS release at 9c551417. On its own this cut encoding CPU time by 11%, but the launch was bound by loading, so the clock barely moved.

Second, Parquet text pages are now decoded in C. The previous reader walked the pages in Python and held the interpreter lock while the large tokenizer.json was parsed beside it, so the two slowed each other down. One native call now parses the v1 page headers, decodes Snappy and compacts the pages on an OpenMP team without the lock. It takes a single row group whose largest column is flat, Snappy-compressed and at least 32 MiB; any other file goes to Arrow's own reader. The reader is the one the GPT-OSS release ships. In a CPU-only screen on 16 CPUs, the two changes together cut the median launch from 0.471 s to 0.416 s in the clock against the previous release.

## Correctness and reproduction

Every token ID and attention mask matched Hugging Face on 220,000 generated rows made to stress the split rules, encoded by the shipped library with the Nemotron tokenizer: runs of letters, digits, spaces, newlines, punctuation, slashes and apostrophes that put class changes at every offset of a 64-byte window, long ASCII rows with one non-ASCII character, and added-token markers. An audit on 26 generated Parquet layouts (nulls, large_string, dictionary and v2 pages, delta encodings, zstd, many row groups, very large pages, logs, code, mixed scripts and long documents) found no mismatched row against stock through the kit's tokenize stage, every layout on the native path. On each of those layouts the release's validator also passed, and with them its 10,661 adversarial rows and 261 nullable large_string rows. The kit's batch digest check matched stock on every launch of the pinned sample.

Ten mutations of the split rules checked the fuzz on the same Tekken source. It caught every mutation that changes output, and five survived because they are equivalent on this vocabulary, whose ordinary tokens and merges are the same as Mistral Small 4's. Merging digit runs into one piece, or dropping the digit starts, cannot change output, because no ordinary token or merge contains an ASCII digit next to another byte. Removing the three-byte margin at the end of a window cannot change output, because that margin only holds back contraction and digit-group starts, which Tekken does not have. Moving the 12-byte non-ASCII threshold only changes which of two exact paths encodes a window. Dropping the length compare from the medium table cannot change output either: a 9 to 16 byte key is fully set by its first and last 8 bytes, and all 36,454 other-length keys that share them with a token probe to the same result with and without the compare.

Four cold launches of the literal manifest command, alternating this release and stock, each from an empty scratch directory and model cache, took 116, 137, 114 and 141 s including the model download and produced the same batch digest, `e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5`. Measured commit `6de0bab8129dad2fa15a0428421d954001db2199`. [Cold rehearsal](artifacts/cold.json) · [Cold measurements](artifacts/cold-measurements.json)

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5 --root /tmp/nemotron-comparison --out /tmp/nemotron-result
```

The prebuilt library `halo/data/preprocessed/tekken-cpu-x86_64.so` (83,864 bytes, SHA-256 `8cd29684214d5371698087ad665e2b4c3aa787c2d3ffe08b7fdbccd238edddaa`) rebuilds byte for byte with `sh scripts/build-tekken-cpu.sh`, which requires GCC 11.4.0 and GNU ld.bfd 2.38, targets generic x86-64 (`-march=x86-64 -mtune=generic`) and links OpenMP for the page decoder. It holds code and the Unicode class table generated from tokenizers 0.23.1, no model data, and writes no files at runtime. If it cannot load, the tokenizer compiles the same sources with the image's C compiler and the page reader falls back to Arrow. Unsupported tokenizer layouts and inputs use Hugging Face.

## Builds on

The Tekken encoder, its tables, the added-token handling and the Unicode class table come from the team's previous Nemotron 3.5 release at 4ed7ff842538599713780079ec6b2dce8e9f357e. The 64-byte class-mask splitter, the batched vocabulary probes and the native Parquet page decoder follow the team's GPT-OSS release at 9c551417. The packed Arrow output and row filter come from the opt-mistral releases (f8999883, 02a4463e) and halo-tokenizer-engine PR #1 (6b033bce).

## Platforms used

Modal ran both comparison pairs and the four-launch cold rehearsal in one H100 container with 16 pinned CPUs, in the official public.ecr.aws/whitecircle/halo:hopper-1.3.0 image. nvidia-smi in that container reported one NVIDIA H100 80GB HBM3; lscpu reported 16 CPUs, one thread per core, one socket and the model name as unknown. The CPU16 kit records gpu_name as null. Modal CPU-only containers ran the screens and the 26-layout audit. A Modal H100 measured the previous release.

## Limits

The measurement covers packed raw-text tokenization on the 16-CPU row: tokenizer construction, sample loading, encoding and filtering. Whole-launch timing also includes interpreter startup and digest verification. Training, other hardware and peak memory were not measured. The stock-relative ratio moves with the host's speed, which is why both pairs compare against the previous release in the same container.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
