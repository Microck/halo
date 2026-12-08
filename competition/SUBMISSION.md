# Native Gemma 4 tokenization on 16 CPUs

Track `opt-gemma` · Model `google/gemma-4-26B-A4B-it` · Category `tokenization` · Team lead: @Microck · Branch `opt/gemma-native-tokenization`

On 100,000 pinned FineWeb-Edu documents, throughput rose from 3,196,943.1 to 182,216,414.3 text-tokens/s (57.00×). The median scored interval fell from 32.383 s to 0.568 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks. Both thread variables, OMP_NUM_THREADS and RAYON_NUM_THREADS, were unset in every comparison and rehearsal launch. On a separate CPU16 host, five pairs measured 1.1184× over the preceding native Gemma encoder. The stock and native rates vary across hosts. [Official receipt](artifacts/result.json)

The loader compiles the JSON reader, model builder and encoder concurrently with Parquet decoding. A 16-byte scanner recognizes ASCII letters and spaces, then cuts only where the current model proves that no merge can cross. Other byte pairs use the model’s boundary table. The encoder reads the tokenizer’s vocabulary and merge ranks at launch. Where no merge can cross two adjacent bytes, workers can encode the spans independently. They preserve the lowest-rank, leftmost BPE ordering, recognize added tokens and write IDs and masks into Arrow arrays in document order.

The native path requires a compatible C compiler and supported tokenizer layout. Other layouts and unsupported dataset views use the ordinary HF row processor. The separate differential checked every ID and mask on the corpus and 4,790 adversarial rows. The shared Parquet and Arrow code comes from the team's Mistral Small 4 implementation at `d05b4d7676a55a3042c3e042818e52a4ec8ba0be`. [Mistral track branch](https://github.com/Microck/halo/tree/opt/mistral-batched-tokenization)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Measured commit `e9b5d588fcc95ebe24db1869ec2463f334e3b52e`. The command runs on both checkouts. Four launches with checkout and setup took 310.54 seconds. [Cold rehearsal](artifacts/cold.json)

## Platforms used

Modal ran the Hugging Face differential and clean CPU16 comparisons in the public Hopper 1.3.0 image. The final five-repeat comparison and four-launch rehearsal each used one H100 host. Tokenization used the CPUs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
