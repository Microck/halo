# Native Gemma 4 tokenization on 16 CPUs

Track `opt-gemma` · Model `google/gemma-4-26B-A4B-it` · Category `tokenization` · Team lead: @Microck · Branch `opt/gemma-native-tokenization`

On 100,000 pinned FineWeb-Edu documents, throughput rose from 3,304,765.5 to 211,187,816.9 text-tokens/s (63.90×). The median scored interval fell from 31.327 s to 0.490 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks. Both thread variables, OMP_NUM_THREADS and RAYON_NUM_THREADS, were unset in every comparison and rehearsal launch. These results come from two back-to-back five-pair comparisons on one H100 host. The preceding encoder, e9b5d588, measured 59.54× against stock on this host. The ratio improved by 7.3%. The ten-pair direct CPU16 comparison measured 1.0991× over that encoder. [Official receipt](artifacts/result.json)

The preceding encoder had measured 57.40× on its earlier matched H100 and 57.00× in a separate H100 comparison. On this host its stock and native rates were 3.26M and 194.29M tokens/s. The initial five-pair direct CPU16 comparison of this change improved raw throughput by 16.50%, within the kit's 18.23% noise margin. The ten-pair comparison returned 1.0991×. All four checks passed in both. [Earlier separate-host result for e9b5d588](artifacts/separate-host-result.json) · [Five-pair direct](artifacts/five-pair-head-comparison.json) · [Ten-pair direct](artifacts/previous-head-comparison.json) · [Preceding encoder on the paired host](artifacts/same-host-preceding-encoder.json)

Gemma workers decode the vocabulary and merge arrays independently from the local tokenizer. The open-addressed vocabulary and merge indices store a seven-bit hash tag beside each entry. A mismatched tag skips a memory read. A matching tag still requires an exact key comparison. Workers use 16-byte vectors to identify model-proven boundaries and then emit tokens in document order, preserving the lowest-rank, leftmost BPE ordering. During input loading, independent Parquet pages decompress while the native compactor builds and the reader loads the other columns.

The native path requires a compatible C compiler and supported tokenizer layout. Other layouts and unsupported dataset views use the ordinary HF row processor. The separate differential checked every ID and mask on the corpus and 4,790 adversarial rows. The shared Parquet and Arrow code comes from the team's Mistral Small 4 implementation at `d05b4d7676a55a3042c3e042818e52a4ec8ba0be`. The concurrent Parquet reader is ported from shared tokenizer engine commit `6b033bce49a37df8c061207952f40b6264d16aa2`. [Mistral implementation](https://github.com/Microck/halo/commit/d05b4d7676a55a3042c3e042818e52a4ec8ba0be) · [Shared reader](https://github.com/Microck/halo-tokenizer-engine/commit/6b033bce49a37df8c061207952f40b6264d16aa2)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Measured commit `b658892edd1aae7dc0d442b63cf383c5d91727a1`. The command runs on both checkouts. Four launches with checkout and setup took 649.41 seconds. [Cold rehearsal](artifacts/cold.json)

## Platforms used

Modal ran the HF differential and comparisons in the public Hopper 1.3.0 image. The matched stock comparisons, ten-pair direct comparison and four-launch cold rehearsal each requested H100 with automatic upgrades disabled. The CPU16 kit records gpu_name as null. Each worker captured NVIDIA H100 80GB HBM3 with nvidia-smi, and both sides of each comparison shared one allocation.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
