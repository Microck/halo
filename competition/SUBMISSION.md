# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @Microck
- Branch of the public fork that holds the final code: opt/inkling-fused-softcap-glu

## What changed and why

Four Triton kernels replace chains of eager ops in the Inkling 2 family, each as one forward and one closed-form backward in fp32. `halo/kernels/fused_glu.py` computes the softcapped SwiGLU over the packed `[gate | up]` expert output; the expert-parallel MoE layers use it once a bit-exact probe shows the module computes that formula. `halo/kernels/inkling2_residual.py` fuses the block and message attention residuals over the stacked block states, so the RMS-normed stack is never materialized, and fuses the Mini message gate's normed input and its tanh mix. In `halo/models/attention/inkling2_relative_flex.py`, a padded batch makes one FlexAttention call with a per-batch block mask instead of one call per row. The design expects fewer kernel launches and fewer materialized intermediates to make each step faster and lower peak memory; the table below gives the measured rate and memory at each point.

In an earlier B200 run at 1024x1 with routing and gate weights pinned, the head matches the base bit for bit when its kernels run their eager forms. Against an fp64 reference, the step-1 LoRA gradient has relative L2 1.488 on the base eager path and 0.399 on the fused head. The raw output of that run and a profiler summary of the base are in `competition/artifacts/dev-b200/`; neither is part of the judged result.

The change's own CPU test files (`tests/cpu/kernels/test_inkling2_residual.py`, `tests/cpu/models/test_inkling2_softcapped_glu.py`, `tests/cpu/models/test_inkling2_relative_flex.py`) hold 45 tests. With the other five Inkling 2 CPU test files, 88 tests pass in the Halo image.

## Result

Tokens per second per GPU, geometric mean over the reference row's points: 2440.0 on the base, 3586.5 with the change, a gain of 1.470. One H200, Inkling-2-Mini LoRA SFT, 25 steps, seed 42, one discarded warm-up and 3 interleaved repeats per side. Every repeat passed the kit's checks.

| Point | Base tok/s | Head tok/s | Speedup | Base / head GiB |
|---|---:|---:|---:|---|
| seq 1k, batch 1 | 1146.7 | 1276.4 | 1.113 | 53.6 / 52.7 |
| seq 1k, batch 16 (largest) | 2703.0 | 5178.3 | 1.916 | 119.2 / 104.5 |
| seq 2k, batch 1 | 2209.9 | 2552.8 | 1.155 | 58.0 / 56.2 |
| seq 2k, batch 8 (largest) | 2862.6 | 4908.6 | 1.715 | 119.2 / 104.5 |
| seq 4k, batch 1 | 2671.4 | 3996.8 | 1.496 | 66.7 / 63.1 |
| seq 4k, batch 5 (largest) | 2901.3 | 4650.4 | 1.603 | 136.6 / 118.3 |
| seq 8k, batch 1 | 2742.0 | 4046.7 | 1.476 | 84.2 / 76.9 |
| seq 8k, batch 2 (largest) | 2815.6 | 4235.8 | 1.504 | 119.2 / 104.5 |
| seq 16k, batch 1 (also largest) | 2612.7 | 3721.7 | 1.424 | 119.2 / 104.5 |
| seq 32k, batch 1 | does not fit | does not fit | - | - |

No point is slower. The full report and per-launch result are in `competition/artifacts/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

`compare.py measure` runs one launch of one tree, the checkout it is run from, so run it once in a base checkout and once in a head checkout. One H200. From an empty Hub cache and scratch root the first launch, with the 19 GB model download, the data build and kernel compiles, took 190 s; later launches take about 90 to 100 s. `competition/artifacts/cold-rehearsal.json` records that rehearsal: base, head and base again, with seconds, rate, peak memory and losses for each launch.

## What it builds on

Nothing.

## Limits

The row names 12 points. seq 32k fits on one H200 on neither the base nor the head, so it is not measured, and seq 16k fits only at batch 1, so its largest-batch point is the same launch. The gain is the geometric mean over the 9 distinct points both sides fit. Only H200 is measured for this result. The gradient parity figures above come from an earlier B200 run that is not part of the result; on H200 every repeat passed the kit's loss checks. The batched FlexAttention path only runs at batch 2 and above. The fused residual kernels have no switch to turn them off on CUDA; `HALO_FUSED_GLU=0` turns off the GLU kernel only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
