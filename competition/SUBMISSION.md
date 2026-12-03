# Batched raw-text tokenization for Mistral Small 4

Track: opt-mistral. Category: tokenization. Model: `mistralai/Mistral-Small-4-119B-2603`. Team lead: @Microck.

Halo now passes up to 512 raw documents per worker to its Hugging Face fast tokenizer. Each document keeps its own truncation limit and trailing EOS. Rejected rows keep their positions until the existing filter drops them.

## Result

On `mistral-small-4-tokenization-cpu16`, median throughput rose from 5,136,905.6 to 5,574,842.9 text tokens/s (+8.53%). Median launch time fell from 37.2 to 35.8 seconds. The kit matched the output batch digests across five interleaved repeats per side on FineWeb-Edu. The result and the single-observation diagnostic are in [artifacts](artifacts/).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

## Platforms used

Modal ran the tests and measurements in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on H100 nodes. Each launch used 16 pinned CPUs. The official measurements used the existing Hugging Face backend and the row's tokenizer and corpus revisions.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
