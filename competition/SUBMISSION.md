# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3.5-35B-A3B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3.5-35b-a3b-sft-ep8
- Best-use tracks: none
- Team lead: @Microck
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

On Hopper, FLA refuses its fused gated chunk backward under the Triton release in the competition image. Halo normally computes those gradients with eager torch. The new path computes the causal score gradient once per chunk and value head. A second kernel reuses it across key tiles to compute query, key, weight and gate gradients.

## Result

The one-H200 layer profile records forward and backward time, peak allocated memory and per-sample kernel time in `competition/artifacts/gdn-layer-profile.json`. The EP8 reference result is pending.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3.5-35b-a3b-sft-ep8 --point 4096x1
```

The reference command requires eight GPUs. The differential tests run on one H200 with `torchrun --standalone --nproc_per_node=1 tests/gpu/kernels/test_gdn_bwd_hopper.py`.

## What it builds on

The arithmetic follows Halo’s torch implementation of FLA’s gated delta backward. The backend uses FLA’s dispatcher and packed chunk indices.

## Limits

The fast path handles 128-wide half-precision key and value heads with FP32 gates in 64-token chunks. The layer profile excludes the optimizer, MoE and expert-parallel communication.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
