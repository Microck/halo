# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @Microck
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

The Muse Glimmer text decoder uses a Triton kernel to compute centered RMSNorm and add its result to the residual. After attention the same kernel also computes the pre-MLP norm. The backward pass combines both residual gradients and preserves activation rounding at their junction. Additional kernels normalize the decoder input, queries and keys, and compute the SiLU gate multiplication in the MLP.

## Result

The official row scored 2,296.8 to 2,785.9 tokens/s/GPU on one H200. Both checkouts used seed 42 and three repeats per point.

| Sequence | Batch | Base tok/s | Head tok/s |
| ---: | ---: | ---: | ---: |
| 1024 | 1 | 1,502.7 | 1,679.7 |
| 1024 | max (16) | 2,542.7 | 3,138.3 |
| 2048 | 1 | 2,124.8 | 2,618.7 |
| 2048 | max (8) | 2,522.5 | 3,109.3 |
| 4096 | 1 | 2,366.3 | 2,877.2 |
| 4096 | max (5) | 2,513.2 | 3,087.4 |
| 8192 | 1 | 2,438.7 | 2,965.4 |
| 8192 | max (2) | 2,462.9 | 3,015.5 |
| 16384 | 1 | 2,431.8 | 2,964.5 |
| 16384 | max (1) | 2,431.8 | 2,964.5 |
| 32768 | 1 | OOM | OOM |
| 32768 | max (none fit) | OOM | OOM |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Hardware: one NVIDIA H200.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Platforms used

Modal supplied CPU containers for staging and an H200 for the single-container sweep. A separate H200 ran the four cold-rehearsal launches.

## Limits

At 32768 tokens, both checkouts exceeded H200 memory even at batch 1. At 16384 tokens, batch 1 was the largest fitting batch.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
