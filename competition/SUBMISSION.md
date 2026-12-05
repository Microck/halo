# Mistral Small 4 tokenization on 16 CPUs

Track: opt-mistral. Category: tokenization. Model: `mistralai/Mistral-Small-4-119B-2603`. Team lead: @Microck. Submission branch: `opt/mistral-batched-tokenization`.

On the pinned FineWeb-Edu sample, median throughput rose from 4,571,303.9 to 6,156,036.7 text tokens/s (+34.67%). Median whole-launch time fell from 40.7 to 33.7 seconds. The reference kit matched the output batch digests across five interleaved repeats per side. [Sweep and paired diagnostic](artifacts/)

Each worker sends up to 512 raw documents to the existing Hugging Face fast tokenizer. Each document keeps its own truncation limit and trailing EOS. The offline filter reads token-list lengths and attention masks directly in Arrow. It returns an all-valid split as-is and keeps logical row order when it selects a subset. The timing covers raw-text tokenization, including tokenizer and dataset loads. Packing and VLM processing have no timing claim here.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

## Platforms used

Modal ran the CPU parity tests, paired diagnostic, five-repeat sweep and four-launch cold rehearsal in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each job used one H100 node and each benchmark launch used 16 pinned CPUs.

- Lovable generated the results site from two build prompts (the site, then the explorer) and hosts it. Its interactive explorer shows this entry's 1 measured point, linked to its source file. [Results page](https://white-halo-results-atlas.lovable.app/opt-mistral).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
