# Native Gemma 4 tokenization on 16 CPUs

Track `opt-gemma` · Model `google/gemma-4-26B-A4B-it` · Category `tokenization` · Team lead: @Microck · Branch `opt/gemma-native-tokenization`

On 100,000 pinned FineWeb-Edu documents, throughput rose from 3,856,623.9 to 290,159,774.9 text-tokens/s (75.24×). The median scored interval fell from 26.844 s to 0.357 s, and the median launch to exit fell from 43.0 s to 16.3 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks. OMP_NUM_THREADS and RAYON_NUM_THREADS were unset in every launch. [Official receipt](artifacts/result.json)

Most of the change from this entry's earlier 63.90× receipt comes from the host, not the code. The final comparisons ran on one H100 VM, where the preceding release, `fa3366a8`, measured 73.07× against stock in the same container, immediately before this commit's comparison. This commit improved on it by 2.96%. A second pair on the same VM measured 72.63× and 75.19×, an improvement of 3.53%. [Preceding release on this host](artifacts/same-host-preceding-encoder.json) · [Second pair](artifacts/paired-runs.json)

## What changed

The tables, the encoder and the Parquet page reader now load from one prebuilt library, so the clock no longer includes three compiler runs. The library targets generic x86-64 and links only libc and libgomp. If it cannot load, the same sources compile at load time. The kit loads the tokenizer twice in one process, so each tokenizer owns its tables, and per-worker caches are reset when a different tokenizer uses them.

The vocabulary and merge tables are now built on all pinned CPUs instead of four. Workers also share multi-token BPE results through one table per tokenizer that they update with atomic compare-and-swap, so a word one worker has merged is not merged again by the others. Each shared entry is keyed by the exact bytes and published only after it is complete.

## Where the time goes

Timers around the measured path on the final host show the trade. These are medians of three cold launches, in seconds from the clock start. [Stage split](artifacts/phase-split.json)

| Stage | Preceding release | This commit |
|---|---:|---:|
| Parquet read finished | 0.126 | 0.125 |
| Tables ready | 0.178 | 0.130 |
| Encoding after the tables are ready | 0.188 | 0.224 |
| Scored interval | 0.371 | 0.362 |
| CPU seconds in the clock | 4.10 | 4.78 |

Removing the compiles makes the tables ready 48 ms earlier. The prebuilt encoder then takes 36 ms longer and uses more CPU time, which returns most of that gain. On this host compilation is cheap. In CPU-only screens, where compiling took longer, the same change measured a larger gain.

## Correctness

A differential checked every token ID and mask against Hugging Face on the 100,000 pinned rows and on 4,790 adversarial rows. A separate audit on 22 generated corpora found no mismatched row. The corpora covered markers, logs, mixed scripts, long documents, empty and null rows, dictionary and delta encodings, multiple row groups and very large pages. Inputs with nullable or large_string text columns use Hugging Face. [Differential](artifacts/differential.txt)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Measured commit `55c2e35a07de3eb28ff3041da79761805131c311`. The command runs on both checkouts. Four fresh-container launches, alternating this commit and stock, took 62, 87, 60 and 88 s, and 300 s including checkouts. [Cold rehearsal](artifacts/cold.json)

The prebuilt library `halo/data/preprocessed/gemma-cpu-x86_64.so` has sha256 `0e0600d0a0149a00b1e69df189f9ec158cb51d2828ed68fa731cbef74d1acba5`. `sh scripts/build-gemma-cpu.sh` rebuilds it byte for byte with gcc-11 11.4.0 and binutils 2.38, using `-O3 -march=x86-64 -mtune=generic`. It contains no data.

The shared Parquet and Arrow code comes from the team's Mistral Small 4 implementation at `d05b4d7676a55a3042c3e042818e52a4ec8ba0be`. The concurrent Parquet reader is ported from shared tokenizer engine commit `6b033bce49a37df8c061207952f40b6264d16aa2`. [Mistral implementation](https://github.com/Microck/halo/commit/d05b4d7676a55a3042c3e042818e52a4ec8ba0be) · [Shared reader](https://github.com/Microck/halo-tokenizer-engine/commit/6b033bce49a37df8c061207952f40b6264d16aa2)

## Platforms used

Modal ran the Hugging Face differential, the generated-corpus audit, the test suites and the CPU-only screens in the public Hopper 1.3.0 image. Both comparison pairs and the four-launch cold rehearsal ran on one Brev H100 VM in the same image, with 16 pinned CPUs of an AMD EPYC 9334. The CPU16 kit records gpu_name as null. nvidia-smi in each comparison container reported one NVIDIA H100 PCIe.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
