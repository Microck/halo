# Qwen3.5 gated delta backward on Hopper

The custom Qwen3.5-0.8B SFT workload reached **1.307× the baseline throughput** across twelve points on one H200. This is the geometric mean after applying Halo’s per-point timing-noise rule. Every point cleared its timing-noise margin. The table gives raw reductions in whole-step time.

| Tokens | Batch 1 time saved | Largest base batch | Time saved at that batch |
|---:|---:|---:|---:|
| 1,024 | 17.1% | 91 | 26.6% |
| 2,048 | 14.9% | 46 | 25.5% |
| 4,096 | 18.7% | 23 | 24.5% |
| 8,192 | 32.0% | 11 | 25.5% |
| 16,384 | 27.5% | 5 | 21.9% |
| 32,768 | 22.8% | 2 | 23.2% |

The FLA release in the Hopper image refuses its fused gated delta backward on SM90. Halo’s baseline uses eager Torch at that call. The replacement computes the causal score gradient once per chunk and value head. A second Triton kernel reuses it across key tiles. FLA retains control of dispatch on other hardware.

## Measurement

Each checkout trained rank-16 attention LoRA on identical masked UltraChat rows. Each point has three fresh launches per side with the same seed. The timed window covers updates 3–8, including gradient clipping and AdamW. Per-step loss bands, mean-loss checks and input digests passed at every point. Each maximum batch has a recorded base OOM at the next integer batch.

The checkpoint was chosen after a pilot of one launch per side at 1,024 and 8,192 tokens, batch one, on three Qwen3.5 checkpoints without a reference row. Whole-step time fell 30.2% and 32.2% on 0.8B, 18.5% and 22.2% on 4B, and 20.3% and 14.8% on 27B. The sweep used 0.8B, which had the largest gain and the shortest launches. The pilot records are in `competition/artifacts/dense-sft/selection.json`.

The representative 8,192-token, batch-one command is in `competition/submission.yaml`. It runs from either clean checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The two base and two candidate cold launches took 8.44 minutes in total. Each cold launch started from an empty cache and built its corpus in the same process. Their mean times over updates 3–8 were 351 and 348 ms on the base and 413 and 259 ms on the candidate, and their per-launch median update times were 312 and 307 ms against 229 and 217 ms. Update 7 was slow in all four cold launches, and update 8 of the first candidate launch took 1.13 s. The complete sweep driver and pinned workload are in `scripts/benchmarks/qwen35-gdn/`. Raw rates, losses, timing samples, memory probes and logs are in `competition/artifacts/dense-sft/`.

## Transfer and scope

On the released Qwen3.5-35B-A3B, one-rank LoRA on one H200 cut whole-step time by 13.1% at 1,024 tokens and 22.4% at 8,192 tokens, both at batch one. GDN accounted for 50.4% and 46.8% of eager step time. The 35B experiment had frozen base weights and no expert-parallel communication. The official 35B EP8 full-SFT row remains unmeasured.

Team lead @Microck. Track `opt-hf`, category `sft-step-time`, branch `opt/hf-hopper-gdn-bwd`. The kernel builds on Halo’s Torch arithmetic and FLA’s backend dispatcher. The fast path requires 128-wide half-precision key and value heads, FP32 gates and 64-token chunks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
