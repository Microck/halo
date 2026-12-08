# Native Gemma 4 tokenization on 16 CPUs

Track `opt-gemma` · Model `google/gemma-4-26B-A4B-it` · Category `tokenization` · Team lead: @Microck · Branch `opt/gemma-native-tokenization`

On 100,000 pinned FineWeb-Edu documents, throughput rose from 3,602,304.3 to 130,775,113.3 text-tokens/s (36.30×). The median scored interval fell from 28.739 s to 0.792 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks. Both thread variables, OMP_NUM_THREADS and RAYON_NUM_THREADS, were unset in every comparison and rehearsal launch. [Official receipt](artifacts/result.json)

The loader compiles the model reader and encoder while Parquet pages decompress. The encoder reads the tokenizer’s vocabulary and merge ranks at launch. Where no merge can cross two adjacent bytes, workers can encode the spans independently. They preserve the lowest-rank, leftmost BPE ordering, recognize added tokens and write IDs and masks into Arrow arrays in document order.

The native path requires a compatible C compiler and supported tokenizer layout. Other layouts and unsupported dataset views use the ordinary HF row processor. The separate differential checked every ID and mask on the corpus and 4,790 adversarial rows. The shared Parquet and Arrow code comes from the team's Mistral Small 4 implementation at `d05b4d7676a55a3042c3e042818e52a4ec8ba0be`. [Mistral track branch](https://github.com/Microck/halo/tree/opt/mistral-batched-tokenization)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Measured commit `beb147b541daa9bbb74fa361ac8d475ebe3338a9`. The command runs on both checkouts. Four launches with checkout and setup took 284.14 seconds. [Cold rehearsal](artifacts/cold.json)

## Platforms used

Modal ran the Hugging Face differential and clean CPU16 comparisons in the public Hopper 1.3.0 image. The final five-repeat comparison and four-launch rehearsal each used one H100 host. Tokenization used the CPUs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
