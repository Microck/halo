# Native Gemma 4 tokenization on 16 CPUs

Track `opt-gemma` · Model `google/gemma-4-26B-A4B-it` · Category `tokenization` · Team lead: @Microck · Branch `opt/gemma-native-tokenization`

On 100,000 pinned FineWeb-Edu documents, throughput rose from 3,135,096.5 to 179,961,207.3 text-tokens/s (57.40×). The median scored interval fell from 33.022 s to 0.575 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks. Both thread variables, OMP_NUM_THREADS and RAYON_NUM_THREADS, were unset in every comparison and rehearsal launch. These results come from two back-to-back five-pair comparisons on one H100 host. The preceding encoder, beb147b5, measured 51.76× against stock on this host. The ratio improved by 10.9%. A direct five-pair CPU16 comparison measured 1.1184× over that encoder. [Official receipt](artifacts/result.json)

A separate H100 allocation measured 57.00× for the same e9b5d588 code, at 3.20M stock and 182.22M native tokens/s. The paired host measured 3.06M stock and 158.23M native tokens/s for beb147b5, then 3.14M stock and 179.96M native tokens/s for e9b5d588. The identical beb147b5 encoder previously measured 36.30× on another H100 allocation, at 3.60M stock and 130.78M native tokens/s. On the paired host its ratio changed by 42.6%. Multiplying that receipt by the independent CPU16 gain projects 40.60×. The projection combines rates from different hosts, while the paired figures above use one allocation. [Separate-host receipt](artifacts/separate-host-result.json) · [Preceding encoder on the paired host](artifacts/same-host-preceding-encoder.json)

The loader compiles the JSON reader, model builder and encoder concurrently with Parquet decoding. A 16-byte scanner recognizes ASCII letters and spaces, then cuts only where the current model proves that no merge can cross. Other byte pairs use the model’s boundary table. The encoder reads the tokenizer’s vocabulary and merge ranks at launch. Where no merge can cross two adjacent bytes, workers can encode the spans independently. They preserve the lowest-rank, leftmost BPE ordering, recognize added tokens and write IDs and masks into Arrow arrays in document order.

The native path requires a compatible C compiler and supported tokenizer layout. Other layouts and unsupported dataset views use the ordinary HF row processor. The separate differential checked every ID and mask on the corpus and 4,790 adversarial rows. The shared Parquet and Arrow code comes from the team's Mistral Small 4 implementation at `d05b4d7676a55a3042c3e042818e52a4ec8ba0be`. [Mistral track branch](https://github.com/Microck/halo/tree/opt/mistral-batched-tokenization)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Measured commit `e9b5d588fcc95ebe24db1869ec2463f334e3b52e`. The command runs on both checkouts. Four launches with checkout and setup took 310.54 seconds. [Cold rehearsal](artifacts/cold.json)

## Platforms used

Modal ran the Hugging Face differential and clean CPU16 comparisons in the public Hopper 1.3.0 image. Modal can place an H100 request on H200 hardware. The CPU16 kit records `gpu_name` as null. On the workers for the matched comparisons, the separate-host run and the cold rehearsal, `nvidia-smi` reported NVIDIA H100 80GB HBM3. Both sides of each comparison shared one allocation. [Worker capture](artifacts/hardware.txt)

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
