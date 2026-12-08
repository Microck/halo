# Native Harmony tokenization for GPT-OSS

Track `opt-gpt-oss`. Team lead: @Microck. Branch `opt/gpt-oss-native-tokenization`. Model `openai/gpt-oss-20b`.

Five interleaved runs on 16 pinned CPUs raised throughput from 3,907,603.7 to 159,397,246.4 text-tokens/s (40.792×). The pinned 100,000 FineWeb-Edu documents produced 100,674,116 tokens. All input, batch digest, cold-launch and whole-launch checks passed. Measured commit `495365ab330d532e41fd07abdbff62636b093af0`. [Benchmark evidence](artifacts/)

The native encoder builds the vocabulary and merge ranks from the supplied tokenizer. It recognizes Harmony control tokens before splitting text, uses the installed tokenizer's Unicode character classes for contractions, and preserves token IDs, attention masks and row order. Unsupported layouts use the Hugging Face tokenizer.

[Writeup and per-repeat results](https://huggingface.co/spaces/Microck/gpt-oss-harmony-tokenization)

Each worker caches short pieces and their token IDs. The merge lookup uses a direct table when both IDs are below 256. For other pairs with both IDs below 2,048, a bitmap marks the ranks present in each 64-entry block. Counting the bits before a pair selects its rank from a compact array. Larger pairs use a hash table that verifies both IDs.

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5
```

## What it builds on

The team's Mistral Small 4 implementation supplied the Arrow encoding, packed-row filtering and Parquet reader. The team's Muse implementation supplied the shuffled byte-ID layout and contraction handling. The manifest lists the source commits.

## Timing breakdown

A separate CPU diagnostic spent 0.212 s loading the input and tokenizer, then 0.121 s waiting for model setup. Encoding took 0.585 s wall time and 7.49 CPU seconds. Filtering took 0.022 s. Keeping those stages fixed and dividing encode CPU time evenly across 16 cores gives 0.823 s per sample. The 40× target on the scored host corresponds to 0.644 s. The diagnostic ran on a different host.

The saved recordings from all twelve comparison launches and four rehearsal launches recorded both OMP_NUM_THREADS and RAYON_NUM_THREADS unset, matching the public image. [Recorded environments](artifacts/thread-environment.json)

## Platforms used

Modal ran the comparison on an H100 node in the public Halo Hopper 1.3.0 image. Tokenization used the host CPUs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
