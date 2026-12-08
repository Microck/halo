# Native Harmony tokenization for GPT-OSS

Track `opt-gpt-oss`. Team lead: @Microck. Branch `opt/gpt-oss-native-tokenization`. Model `openai/gpt-oss-20b`.

Five interleaved runs on 16 pinned CPUs raised throughput from 3,619,246.5 to 91,527,200.5 text-tokens/s (25.289×). The pinned 100,000 FineWeb-Edu documents produced 100,674,116 tokens. All input, batch digest, cold-launch and whole-launch checks passed. Measured commit `abbe1966120607de7d928e6c3f0f40ef32f4c3bb`. [Benchmark evidence](artifacts/)

The native encoder builds the vocabulary and merge ranks from the supplied tokenizer. It recognizes Harmony control tokens before splitting text, uses the installed tokenizer's Unicode character classes for contractions, and preserves token IDs, attention masks and row order. Unsupported layouts use the Hugging Face tokenizer.

[Writeup and per-repeat results](https://huggingface.co/spaces/Microck/gpt-oss-harmony-tokenization)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5
```

## What it builds on

The team's Mistral Small 4 implementation supplied the Arrow encoding, packed-row filtering and Parquet reader. The team's Muse implementation supplied the shuffled byte-ID layout and contraction handling. Both source commits are listed in the manifest.

## Timing breakdown

A separate CPU diagnostic spent 0.210 s loading the input and tokenizer, then 0.105 s waiting for model setup. Encoding took 0.464 s wall time and 5.94 CPU seconds. Filtering took 0.010 s. Keeping those stages fixed and dividing encode CPU time evenly across 16 cores gives 0.696 s per sample. The 40× target on the scored host corresponds to 0.695 s. The diagnostic ran on a different host.

## Platforms used

Modal ran the comparison on an H100 node in the public Halo Hopper 1.3.0 image. Tokenization used the host CPUs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
