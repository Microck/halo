# Native Gemma 4 tokenization on 16 CPUs

Track `opt-gemma` · Model `google/gemma-4-26B-A4B-it` · Category `tokenization` · Team lead: @Microck · Branch `opt/gemma-native-tokenization`

On 100,000 pinned FineWeb-Edu documents, throughput rose from 3,237,776.7 to 276,919,145.3 text-tokens/s (85.528×), the lower of two same-host pairs. The median scored interval fell from 31.975 s to 0.374 s, and the median launch to exit fell from 52.1 s to 20.3 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks in all four comparisons. OMP_NUM_THREADS and RAYON_NUM_THREADS were unset in all 48 comparison recordings and all four cold launches. [Official receipt](artifacts/result.json)

This release changes correctness, not speed. In the same Modal H100 container, the previous release (`3972d1f5`) measured 82.446× and 85.710× against stock, and this release 87.855× and 85.528×, so the two pairs moved by +6.6% and -0.2%, within run-to-run noise. The previous release's 75.24× came from a different host, a Brev H100 VM, so the distance between that figure and this one comes from the host. [Previous release on this host](artifacts/same-host-preceding-encoder.json) · [Pairs](artifacts/paired-runs.json)

## What changed

Stock reads each row as a Python string, so a text column that holds malformed UTF-8 stops the run with a decode error. The previous release's encoder took each character's length from its first byte alone, so overlong forms such as `C0 AF`, encoded surrogates such as `ED A0 80`, and lead bytes `F5` and above became byte tokens and the run went on. The encoder checks every multibyte character against Unicode's table of well-formed byte sequences and hands a row that fails to the Hugging Face path, which raises the same decode error as stock. The check sits where the encoder already decodes multibyte characters, so ASCII text never reaches it.

In an alternated CPU-only screen on 16 CPUs, 9 launches per side in one container, the median launch took 0.412 s in the clock against 0.420 s for the previous release, with the same output digest.

The rest comes from the previous release. The tables, the encoder and the Parquet page reader load from one prebuilt library, so the clock includes no compiler runs. The library targets generic x86-64 and links only libc and libgomp. If it cannot load, the same sources compile at load time. The kit loads the tokenizer twice in one process, so each tokenizer owns its tables, and per-worker caches are reset when a different tokenizer uses them.

The vocabulary and merge tables are built on all pinned CPUs. Workers also share multi-token BPE results through one table per tokenizer that they update with atomic compare-and-swap, so a word one worker has merged is not merged again by the others. Each shared entry is keyed by the exact bytes and published only after it is complete.

## Where the time goes

Timers around the measured path on the previous release's host show the trade the prebuilt library made against the release before it. These are medians of three cold launches, in seconds from the clock start. [Stage split](artifacts/phase-split.json)

| Stage | Release before | Previous release |
|---|---:|---:|
| Parquet read finished | 0.126 | 0.125 |
| Tables ready | 0.178 | 0.130 |
| Encoding after the tables are ready | 0.188 | 0.224 |
| Scored interval | 0.371 | 0.362 |
| CPU seconds in the clock | 4.10 | 4.78 |

Removing the compiles makes the tables ready 48 ms earlier. The prebuilt encoder then takes 36 ms longer and uses more CPU time, which returns most of that gain. On this host compilation is cheap. In CPU-only screens, where compiling took longer, the same change measured a larger gain.

## Correctness

A differential checked every token ID and mask against Hugging Face on the 100,000 pinned rows (103,527,061 tokens) and on 4,790 adversarial rows, once with the shipped library and once with an AddressSanitizer and UndefinedBehaviorSanitizer build, which reported nothing. [Differential](artifacts/differential.txt)

A seeded set of 50,000 generated rows (174,832,077 tokens, seed 20261211) matched through both builds with no sanitizer report: characters that grow under NFC or NFKC normalization, such as U+0F76 repeated, long runs of one code point, empty and whitespace-only rows, text that looks like special tokens, rows at the length limit, and random code points from every Unicode plane, in 4,758 tables of one to 4,000 rows, 3,734 of them single-row tables. All 4,028 tables that held malformed UTF-8 raised the decode error. A probe of 23 kinds of malformed sequence, each alone, inside text and repeated, raised every time, and 9 valid characters at the encoding boundaries, from U+0080 to U+10FFFF, matched Hugging Face exactly.

An audit on 26 generated Parquet layouts found no mismatched row against stock through the kit's tokenize stage, and gave the same output as the previous release on the 22 layouts both audits share. The layouts covered markers, logs, code, mixed scripts, long documents, empty and null rows, dictionary, v2 and delta encodings, zstd, multiple row groups and very large pages. Inputs with nullable or large_string text columns use Hugging Face, and a column of only empty rows raises the same error on both sides.

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Measured commit `e20a2533aaa23a3a60c307619135dfc01567eb90`. The command runs on both checkouts. Four fresh-container launches, alternating this commit and stock, took 214, 235, 196 and 225 s including the model download, and 899 s including checkouts. All four produced the batch digest `9613f0d65be5d64ac055383c7ca1835c0b10276be383f923fa81969317d94186`, the same as the previous release. [Cold rehearsal](artifacts/cold.json)

The prebuilt library `halo/data/preprocessed/gemma-cpu-x86_64.so` (30,688 bytes) has sha256 `03cea2074c7b7bedd101cc6dc53e0cc9657df8a9dca31d56a2d3b2f00c44465c`. `sh scripts/build-gemma-cpu.sh` rebuilds it byte for byte with gcc-11 11.4.0 and binutils 2.38, using `-O3 -march=x86-64 -mtune=generic`. The kit image has no gcc-11, so run the script in `ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb` after `apt-get update && apt-get install -y gcc-11 binutils`; there it rebuilds the shipped .so byte for byte. It contains no data.

The shared Parquet and Arrow code comes from the team's Mistral Small 4 implementation at `d05b4d7676a55a3042c3e042818e52a4ec8ba0be`. The concurrent Parquet reader is ported from shared tokenizer engine commit `6b033bce49a37df8c061207952f40b6264d16aa2`. Mistral implementation d05b4d76 (not on a public branch) · Shared reader 6b033bce (private engine repo)

## Platforms used

Modal ran the Hugging Face differential, the sanitizer runs, the generated-row checks, the generated-layout audit, the test suites and the CPU-only screen in the public Hopper 1.3.0 image. Both comparison pairs ran in one Modal H100 container with 16 pinned CPUs in the same image, and the four-launch cold rehearsal ran in a second one. nvidia-smi in each reported one NVIDIA H100 80GB HBM3, and lscpu reported 16 CPUs, one thread per core and the model name as unknown. The CPU16 kit records gpu_name as null.

The row runs on CPUs only, so `run.hardware` is empty. Every comparison ran on 16 pinned CPUs (CPUs 0 to 15, one thread per core) of a Modal H100 container, with the row's 16 map workers. lscpu there reported the CPU model name as unknown.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
