# Native Tekken tokenization for Nemotron 3.5 Lightning on 16 CPUs

Track: opt-nemotron. Category: tokenization. Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. Team lead: @Microck. Submission branch: `opt/nemotron-native-tokenization`.

On the 100,000 pinned FineWeb-Edu documents, throughput rose from 4,345,339.9 to 190,650,480.0 text-tokens/s (43.875×), the lower of two same-host pairs. In the same container, the previous release (6de0bab8) measured 39.765× and 40.927× against stock, so this release is 10.3% and 13.4% faster (43.875× and 46.407×). The median launch spent 0.549 s in the clock against 24.081 s for stock, and 19.7 s against 43.3 s from launch to exit. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks in all four comparisons. All 48 comparison recordings and all four cold launches had OMP_NUM_THREADS and RAYON_NUM_THREADS unset. [Official result](artifacts/result.json) · [Pairs](artifacts/paired-runs.json) · [Environments](artifacts/env-audit.json)

## What changed

The previous release (6de0bab8) builds the Tekken tables from the supplied tokenizer at every launch, splits ASCII text 64 bytes at a time with SSE2 class masks, resolves pieces in batches of 128 with prefetched table probes, and decodes Parquet text pages in C without the interpreter lock. This release changes two things.

First, workers share the results of BPE runs. Each worker keeps its 8,192-slot cache, and a piece that misses it now looks in one write-once table of 2^21 slots shared by every worker before it runs BPE. A worker claims an empty slot with a compare-and-swap, fills it and publishes it with release order. A worker that finds a slot claimed but not yet published skips it and merges the piece itself, so no worker waits on another. On the pinned sample about 70% of BPE runs repeat a piece that an earlier run already merged. The table is the one the team's GPT-OSS encoder uses.

Second, the encoder finds special-token openers sixteen bytes at a time. Only '<' and '[' can open a special token, and checking every byte for them took about 14% of single-thread encode time. SSE2 now compares sixteen bytes at once and jumps to the first candidate, which is checked as before; loads stay inside the row.

In CPU-only screens on 16 CPUs, two containers each, the shared table made the median launch 1.10 to 1.14 times faster in the clock than the previous release, and the opener scan made it 1.05 to 1.10 times faster again.

## Correctness and reproduction

Every token ID and attention mask matched Hugging Face on 220,000 generated rows made to stress the split rules, encoded by the shipped library with the Nemotron tokenizer (20,000 of them through an AddressSanitizer and UndefinedBehaviorSanitizer build, which also encoded the whole pinned sample without a report): runs of letters, digits, spaces, newlines, punctuation, slashes and apostrophes that put class changes at every offset of a 64-byte window, long ASCII rows with one non-ASCII character, and added-token markers. An audit on 26 generated Parquet layouts (nulls, large_string, dictionary and v2 pages, delta encodings, zstd, many row groups, very large pages, logs, code, mixed scripts and long documents) found no mismatched row against stock through the kit's tokenize stage, every layout on the native path. On each of those layouts the release's validator also passed, and with them its 10,661 adversarial rows and 261 nullable large_string rows; on the pinned sample it matched all 100,000 rows (104,641,092 tokens). The kit's batch digest check matched stock on every launch of the pinned sample.

A seeded set of 56,549 generated rows (229,132,638 tokens, seed 20261211) matched Hugging Face through both the shipped library and an AddressSanitizer and UndefinedBehaviorSanitizer build, with no sanitizer report: characters that grow under NFC or NFKC normalization, such as U+0F76 repeated, long runs of one code point, empty and whitespace-only rows, text that looks like special tokens, rows at the length limit, and random code points from every Unicode plane, in 4,762 tables of one to 4,000 rows, 3,734 of them single-row tables. All 4,028 tables that held malformed UTF-8 raised the decode error. Five tables with null rows gave the same result as Hugging Face.

Ten mutations of the split rules, which this release leaves as they were, checked the fuzz. It caught every mutation that changes output, and five survived because they are equivalent on this vocabulary, whose ordinary tokens and merges are the same as Mistral Small 4's. Merging digit runs into one piece, or dropping the digit starts, cannot change output, because no ordinary token or merge contains an ASCII digit next to another byte. Removing the three-byte margin at the end of a window cannot change output, because that margin only holds back contraction and digit-group starts, which Tekken does not have. Moving the 12-byte non-ASCII threshold only changes which of two exact paths encodes a window. Dropping the length compare from the medium table cannot change output either: a 9 to 16 byte key is fully set by its first and last 8 bytes, and all 36,454 other-length keys that share them with a token probe to the same result with and without the compare.

Four cold launches of the literal manifest command, alternating the measured commit and stock, each from an empty scratch directory and model cache, took 68, 92, 66 and 90 s including the model download and produced the same batch digest, `e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5`, the same as the previous release. Measured commit `f5e4d009f3fb67b30a67cd275983073178936c35`. [Cold rehearsal](artifacts/cold.json) · [Cold measurements](artifacts/cold-measurements.json)

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5 --root /tmp/nemotron-comparison --out /tmp/nemotron-result
```

The prebuilt library `halo/data/preprocessed/tekken-cpu-x86_64.so` (87,960 bytes, SHA-256 `27bc9de5c4f78040b157453a9c2cdf1d9ee77bbd678d3f4928a60434008a7132`) rebuilds byte for byte with `sh scripts/build-tekken-cpu.sh`, which requires GCC 11.4.0 and GNU ld.bfd 2.38, targets generic x86-64 (`-march=x86-64 -mtune=generic`) and links OpenMP for the page decoder. The kit image has no gcc-11, so run the script in `ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb` after `apt-get update && apt-get install -y gcc-11 binutils`; there it rebuilds the shipped .so byte for byte. It holds code and the Unicode class table generated from tokenizers 0.23.1, no model data, and writes no files at runtime. The shared table reserves 128 MiB of address space and touches only the pages where pieces land. If it cannot load, the tokenizer compiles the same sources with the image's C compiler and the page reader falls back to Arrow. Unsupported tokenizer layouts and inputs use Hugging Face.

## Builds on

The Tekken encoder, its tables, the added-token handling and the Unicode class table come from the team's earlier Nemotron 3.5 releases at 4ed7ff842538599713780079ec6b2dce8e9f357e and 6de0bab8129dad2fa15a0428421d954001db2199. The 64-byte class-mask splitter, the batched vocabulary probes, the native Parquet page decoder and the shared table of BPE results follow the team's GPT-OSS encoder (release 9c551417). The packed Arrow output and row filter come from the opt-mistral releases (f8999883, 02a4463e) and halo-tokenizer-engine PR #1 (6b033bce).

## Platforms used

Modal ran both comparison pairs in one H100 container with 16 pinned CPUs, in the official public.ecr.aws/whitecircle/halo:hopper-1.3.0 image, and the four-launch cold rehearsal in a second H100 container of the same shape; the cold rehearsal shows correctness and launch time, not the ratio. nvidia-smi in each container reported one NVIDIA H100 80GB HBM3; lscpu reported 16 CPUs, one thread per core, one socket and the model name as unknown. The CPU16 kit records gpu_name as null. Modal CPU-only containers ran the screens and the 26-layout audit.

## Limits

The measurement covers packed raw-text tokenization on the 16-CPU row: tokenizer construction, sample loading, encoding and filtering. Whole-launch timing also includes interpreter startup and digest verification. Training, other hardware and peak memory were not measured. The stock-relative ratio moves with the host's speed, which is why both pairs compare against the previous release in the same container.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
