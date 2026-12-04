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
- Branch of the public fork that holds the final code: opt/meta-glimmer-fused-kernels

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

Nothing.

## Platforms used

Modal ran all GPU work on single H200 containers: profiling, kernel parity tests and pilots, two two-point comparisons of about 24 minutes each, the full row sweep (4.1 H200-hours) and the four-launch cold rehearsal (11 minutes). Modal CPU containers staged the pinned model and data and ran the CPU test suites.

## Limits

The row has 12 entries and nine distinct shapes were measured. At 16384 tokens, batch 1 was the largest fitting batch, so both 16384 entries are one launch. At 32768 tokens, both checkouts exceeded H200 memory even at batch 1.

The kernels run only on one GPU in float32 or bfloat16, and the decoder-norm kernels also need frozen norm weights. Other cases fall back to the stock code, and `HALO_MUSE_FUSED_KERNELS=0` turns the kernels off. Full fine-tuning of the norms, multi-GPU layouts and float16 were not measured.

The cold rehearsal ran the command above twice per side, interleaved, on one H200 from an empty scratch root and Hugging Face cache, in 660 s.

The kit checks compare data, batch digests, step-1 loss and the loss trajectory; they do not compare gradients. The printed step-1 gradient norm matches the base at 1024x1, 2048x1 and 4096x1 but is lower on the head at the other six shapes, for example 4.3 against 1.1 at 16384x1, while mean losses and median gradient norms over the 25 steps agree.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
