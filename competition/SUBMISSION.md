# Native Gemma 4 tokenization on 16 CPUs

Track `opt-gemma` · Model `google/gemma-4-26B-A4B-it` · Category `tokenization` · Team lead: @Microck · Branch `opt/gemma-native-tokenization`

On 100,000 pinned FineWeb-Edu documents (103,527,061 tokens), throughput rose from 3,227,167.4 to 280,554,616.7 text-tokens/s (86.935×), the lower of two same-host pairs. The median scored interval fell from 32.080 s to 0.369 s, and the median launch to exit from 56.2 s to 24.0 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks in all four comparisons. OMP_NUM_THREADS and RAYON_NUM_THREADS were unset in all 48 comparison recordings and all four cold launches. [Official receipt](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/artifacts/result.json) · [Pairs](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/artifacts/paired-runs.json) · [Environments](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/artifacts/env-audit.json)

Both pairs ran in one Modal H100 container. Each pair measured the previous release (`3f3bfa3e`) and this release against stock, each comparison with its own stock run. The first pair ran the previous release first; the second ran this release first. The table gives two ratios for each pair: this release's gain over stock divided by the previous release's, and this release's head throughput divided by the previous release's. They differ because each comparison has its own stock run, and neither isolates the encoder, since the scored interval also covers tokenizer construction, sample loading and filtering. Two paired observations do not establish statistical significance. The previous release's 85.528× came from an earlier run on a different host, so the two results do not isolate the encoder change. [Previous release on this host](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/artifacts/same-host-preceding-encoder.json) · [Second pair](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/artifacts/repeat-result.json)

| Pair | Ran first | Previous release | This release | Gain ratio | Head throughput ratio |
|---|---|---:|---:|---:|---:|
| 1 | Previous release | 77.901× | 86.935× | +11.60% | +8.54% |
| 2 | This release | 74.750× | 88.147× | +17.92% | +16.28% |

## What changed

Workers share the exact encoding of short spans. The BPE result of a span of up to 16 bytes that encodes to at most three tokens, including spans that encode to one token, goes into one table of 2^21 slots shared by every worker of a tokenizer, keyed by the span's length and exact bytes. A vocabulary hit alone does not settle a span's encoding, so the table stores the result BPE produced. A worker claims an empty slot with a compare-and-swap, writes the result and publishes it with release order. A lookup skips a slot that is still being written and, after eight probes without a match, the worker encodes the span itself, so no worker waits on another. The tokenizer's U+2581 space marker is folded while the vocabulary is unpacked, and a model whose symbols hold ambiguous raw spaces uses the Hugging Face path.

The Parquet page headers are read in C by the team's shared reader: the Gemma copies of `parquet-text.c` and `parquet_text.py` differ from those of the Mistral and Nemotron releases in about a dozen lines. One native call, made without the Python lock, lists the text column's PLAIN data pages from their Thrift Compact headers, then decompresses and compacts them on an OpenMP team; any header it does not expect sends the file to the ordinary Parquet reader. Each thread decodes two Snappy pages in alternation, each with its own input and output cursor. The reader runs on min(pages, CPUs, map workers) threads, and the pool that reads the other columns through Arrow uses min(2, map workers) threads.

The row filter, the same `rejected_rows.py` as in the Mistral and Nemotron releases, checks attention masks with one Arrow call over the whole column: when every row's first mask element is nonzero, no row is checked token by token.

The release merges the measured commit eecc33ca onto the previous release line as f54c9594. The merge adds only that line's competition/ files, so outside competition/ the release is byte-identical to the measured commit.

The rest comes from the previous release (e20a2533). The tables, the encoder and the Parquet page reader load from one prebuilt library, so the clock includes no compiler runs, and the library targets generic x86-64 and links only libc and libgomp. The vocabulary and merge tables are built on min(map workers, pinned CPUs) threads, all 16 on this row. Rows with malformed UTF-8 use the Hugging Face path, which raises the same decode error as stock. The kit loads the tokenizer twice in one process, so each tokenizer owns its tables, and per-worker caches are reset when a different tokenizer uses them.

## Correctness

Every token ID and mask matched Hugging Face on 4,790 adversarial rows (493,544 tokens) and the 100,000 pinned rows (103,527,061 tokens), once with the shipped library and once with an AddressSanitizer and UndefinedBehaviorSanitizer build, which reported nothing. A seeded set of 50,000 generated rows (174,832,077 tokens, seed 20261211) matched through both builds; all 4,028 tables that held malformed UTF-8 raised the decode error, and the five tables with null rows used the Hugging Face path. 200,000 rows made to put character-class changes at every offset of a 64-byte window (seed 7, 13,000,196 tokens) matched IDs and masks exactly. A sanitizer build also matched a 12,000-row dictionary and labels fixture at map worker limits of 1 and 16, and ten randomized 9,000-row Snappy tables against PyArrow, with no report.

An audit on 26 generated Parquet layouts (web, code, math, chat, markers, logs, Unicode, long documents, empty and null rows, dictionary, v2 and delta encodings, zstd, uncompressed, multiple row groups, very large pages and large_string) found no mismatched row against stock through the kit's tokenize stage. On the layout of only empty rows, both sides raised the same error. [Differential](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/artifacts/differential.txt)

## Reproduce

Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

The command runs on both checkouts. Measured commit `eecc33cadd6cf7be057348615f7073d9d65fa48c`. Four fresh launches in the gate container, alternating the measured commit and stock, each from an empty scratch directory and model cache, took 82, 112, 82 and 118 s including the model download, and 426 s including checkouts. All four produced the batch digest `9613f0d65be5d64ac055383c7ca1835c0b10276be383f923fa81969317d94186`, the same as the previous release. [Cold rehearsal](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/artifacts/cold.json)

The row is `gemma4-26b-a4b-tokenization-cpu16` with config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` and 16 map workers. It reads the first 100,000 documents of the pinned dataset file.

| Input | ID | Revision |
|---|---|---|
| Dataset | `HuggingFaceFW/fineweb-edu`, `sample-10BT`, `sample/10BT/000_00000.parquet` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |
| Model | `google/gemma-4-26B-A4B-it` | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |

The prebuilt library `halo/data/preprocessed/gemma-cpu-x86_64.so` (38,880 bytes) has SHA-256 `3367ba116d6aff6e8d2057a5db301176cb995f1a3358143035d884c3ce4de609`. `sh scripts/build-gemma-cpu.sh` rebuilds it byte for byte with gcc-11 11.4.0 and binutils 2.38, using `-march=x86-64 -mtune=generic`. The kit image has no gcc-11, so run the script in `ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb` after `apt-get update && apt-get install -y gcc-11 binutils`. If it cannot load, the same sources compile at load time.

```sh
sh scripts/build-gemma-cpu.sh
```

Sources: [branch](https://github.com/Microck/halo/tree/opt/gemma-native-tokenization) · [submission.yaml](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/submission.yaml) · [build script](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/scripts/build-gemma-cpu.sh)

## Builds on

The shared Parquet and Arrow code comes from the team's Mistral Small 4 implementation at d05b4d7676a55a3042c3e042818e52a4ec8ba0be, and the concurrent Parquet reader from shared tokenizer engine commit 6b033bce49a37df8c061207952f40b6264d16aa2. The native page header reader and the paired Snappy decoder follow the team's Inkling and GPT-OSS encoders. The prebuilt library and the shared table of BPE results come from the previous Gemma releases at 3972d1f505ce628e8a576421473bd5103f11aa80 and e20a2533aaa23a3a60c307619135dfc01567eb90.

## Platforms used

Modal ran both comparison pairs and the four-launch cold rehearsal in one H100 container with 16 pinned CPUs, in the public Halo Hopper 1.3.0 image. nvidia-smi in that container reported one NVIDIA H100 80GB HBM3, and lscpu reported 16 CPUs, one thread per core and the model name as unknown. The CPU16 kit records gpu_name as null. Modal CPU-only containers ran the screens, the Hugging Face differential, the sanitizer runs, the generated-row checks and the 26-layout audit in the same image.

The gate ran as one Modal function on that image with 16 CPUs and one H100. It cloned the public upstream repository, fetched the two commits, checked that neither changes `scripts/benchmarks/reference`, removed `OMP_NUM_THREADS`, `RAYON_NUM_THREADS` and Hugging Face tokens from the environment, and checked out each side detached before its run. In each pair it ran `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5` on each release, and the cold rehearsal ran the reproduce command four times from empty scratch and model caches. [Comparison receipt](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/artifacts/result.json) · [Cold receipt](https://github.com/Microck/halo/blob/06d7e50c3873504e3dc7ae6f604e3b33193ddb5b/competition/artifacts/cold.json)

The row runs on CPUs only, so `run.hardware` is empty. Every comparison ran on 16 pinned CPUs (CPUs 0 to 15, one thread per core) of a Modal H100 container, with the row's 16 map workers. lscpu there reported the CPU model name as unknown.

## Limits

This path supports packed raw text with the validated Gemma BPE layout. Other tokenizer layouts, indexed datasets, nullable or large_string text and truncated or chat inputs use Hugging Face. The prebuilt library targets x86-64 Linux; other hosts compile the sources and need a C compiler. The measured gain covers tokenization and its input loads. Training throughput was not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
