# Native Harmony tokenization for GPT-OSS

Track `opt-gpt-oss` · Model `openai/gpt-oss-20b` · Category `tokenization` · Team lead: @Microck · Branch `opt/gpt-oss-native-tokenization`

On 100,000 pinned FineWeb-Edu documents (100,674,116 tokens), throughput rose from 4,522,811.5 to 433,352,365.0 text-tokens/s (95.815×), the lower of two same-host pairs. The median scored interval fell from 22.259 s to 0.232 s, and the median launch to exit from 38.7 s to 16.4 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks in all four comparisons. OMP_NUM_THREADS and RAYON_NUM_THREADS were unset in all 48 comparison recordings and all four cold launches. [Official receipt](artifacts/result.json) · [Pairs](artifacts/paired-runs.json) · [Environments](artifacts/env-audit.json)

In the same Modal H100 container, the previous release (`9c551417`) measured 80.006× and 82.196× against stock, and this release 95.815× and 97.551×, so it is 19.8% and 18.7% faster. The first pair ran the previous release first; the second ran this release first. The previous release's 80.247× came from an earlier container, and the stock-relative ratio moves with the host. [Previous release on this host](artifacts/same-host-preceding-encoder.json) · [Second pair](artifacts/repeat-result.json)

## What changed

Each encoder block is one Arrow batch. The column is cut into blocks of at least 256 KB of text, sized so that each worker gets at most about eight of them, and each block writes its token IDs and row offsets into its own region of one buffer. Arrow list arrays wrap those regions directly, so no pass moves the token IDs after encoding. A row the native encoder declines is encoded by Hugging Face into the same region, and the block resumes after it.

The row filter asks Arrow once, for the whole column, whether every row has a nonzero first mask element, and checks masks row by row only when that fails or a mask is null.

Each thread of the native Parquet reader decodes two Snappy pages in alternation, each with its own input and output cursor, so one page's next tag load can proceed while the other page copies its bytes. Literals and non-overlapping copies of at most 16 bytes take a table-driven fast path. The reader runs on min(pages, CPUs, map workers) threads. While it decodes the text pages, a pool of min(2, map workers) threads reads the other columns and any dictionary-encoded prefix through Arrow, so a row with one map worker runs one helper.

Measured commit `56e4c8f508b21b289bdf5886d8676675f1b702bb`. The release commit `bbfbb79c7ab02f964a62eaad1fc0fd24d72eec05` adds one line to that: the helper pool size in halo/data/preprocessed/parquet_text.py changed from 2 to min(2, map workers). With 16 map workers, as on this row, both commits start 16 OpenMP threads and 2 helpers, and the shipped library is the same file. With one map worker the release starts one of each. The release tree gave the same 100,000-row output, content SHA-256 `ea1f4b362cba9fb02f5bdd1b1b4f13241bd0a8a33cf168711b65f74480ceb70c`, as the measured commit.

## Implementation

The rest comes from the previous release. One prebuilt generic x86-64 library holds the Harmony byte encoder, the vocabulary reader and the Parquet page reader. Each tokenizer builds fresh vocabulary and merge tables from its own tokenizer.json on up to eight threads while the dataset loads. For ASCII text, SSE2 byte-class masks over a 64-byte window give every Harmony piece start, and a window whose first twelve bytes hold a non-ASCII byte goes to the scalar splitter. A piece of up to sixteen bytes that is a whole vocabulary entry is found by direct lookup; other pieces merge with a short array pass, or with a heap ordered by rank and position for pieces over 64 bytes, which applies the same merges as Hugging Face. Each worker keeps a bounded cache of recent pieces, and a write-once table shared by the workers of one launch holds merge results; a hit requires equal bytes. The library stores no tokenizer tables, corpus data or results between launches. A null text row encodes as an empty row, which Halo rejects exactly as it does with Hugging Face. Unsupported tokenizer layouts use Hugging Face.

The reproducible CPU library and grouped merge ranks draw on the team's Inkling tokenization entry, the packed Arrow output and Parquet page reader on the team's Mistral Small 4 implementation, and earlier Mistral and Meta techniques on ASCII scanning and Unicode restart boundaries.

## Correctness

Every token ID, mask and row boundary matched Hugging Face on the 100,000 pinned rows and on 4,130 adversarial rows (302,699 tokens), once with the shipped library and once with an AddressSanitizer and UndefinedBehaviorSanitizer build, which reported nothing. A seeded set of 50,000 generated rows (171,269,624 tokens, seed 20261211) matched through both builds with no sanitizer report: characters that grow under NFC or NFKC normalization, long runs of one code point, empty and whitespace-only rows, text that looks like special tokens, rows at the length limit and random code points from every Unicode plane, in 4,758 tables of one to 4,000 rows, 3,734 of them single-row tables. All 4,028 tables that held malformed UTF-8 raised the decode error, and five tables with null rows gave the same result as Hugging Face. A further 200,000 generated rows (seed 7, 11,130,117 tokens) matched IDs and masks exactly. [Differential](artifacts/differential.txt)

An audit on 26 generated Parquet layouts (web, code, math, chat, markers, logs, Unicode, long documents, empty and null rows, dictionary, v2 and delta encodings, zstd, uncompressed, multiple row groups, very large pages and large_string) found no mismatched row against stock through the kit's tokenize stage. On the layout of only empty rows, both sides raised the same error.

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

The command runs on both checkouts. Four fresh launches in the gate container, alternating the measured commit and stock, each from an empty scratch directory and model cache, took 107, 143, 106 and 127 s including the model download, and 501 s including checkouts. All four produced the batch digest `492a3649e34aa05aa6c7eeb5086016042327a2ca041d9c5bd531457dc9043e58`, the same as the previous release. [Cold rehearsal](artifacts/cold.json)

The prebuilt library `halo/data/preprocessed/harmony-cpu-x86_64.so` (137,112 bytes) has SHA-256 `3fe09888fea9445867656ccab191c789e774262ad4acaf523fd5c76f930cf874`. `sh scripts/build-harmony-cpu.sh` rebuilds it byte for byte with gcc-11 11.4.0 and binutils 2.38, using `-march=x86-64 -mtune=generic`. The kit image has no gcc-11, so run the script in `ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb` after `apt-get update && apt-get install -y gcc-11 binutils`. The library contains code and compiler constants only. If it cannot load, the tokenizer compiles the same sources in a temporary directory.

```sh
sh scripts/build-harmony-cpu.sh
```

## Platforms used

Modal ran both comparison pairs and the four-launch cold rehearsal in one H100 container with 16 pinned CPUs, in the public Halo Hopper 1.3.0 image. nvidia-smi in that container reported one NVIDIA H100 80GB HBM3, and lscpu reported 16 CPUs, one thread per core and the model name as unknown. The CPU16 kit records gpu_name as null. Modal CPU-only containers ran the screens, the Hugging Face differential, the sanitizer runs, the generated-row checks and the 26-layout audit in the same image.

The row runs on CPUs only, so `run.hardware` is empty. Every comparison ran on 16 pinned CPUs (CPUs 0 to 15, one thread per core) of a Modal H100 container, with the row's 16 map workers. lscpu there reported the CPU model name as unknown.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
