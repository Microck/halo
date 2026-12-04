# Qwen3.5 gated delta backward on Hopper

The custom Qwen3.5-0.8B SFT workload reached **1.2995× the baseline throughput** across twelve points on one H200. This is the geometric mean after applying Halo’s per-point timing-noise rule, and every point cleared its timing-noise margin. Each launch is scored by the median time of updates 3–8 and each point by the median of three launches. The sweep ran when launches were scored by the mean of updates 3–8, which gave 1.307×; `scripts/benchmarks/qwen35-gdn/rescore.py` rebuilds every number in the manifest from the same per-update times in the sweep logs. The table gives the median-scored reductions in whole-step time.

| Tokens | Batch 1 time saved | Largest base batch | Time saved at that batch |
|---:|---:|---:|---:|
| 1,024 | 17.2% | 91 | 24.9% |
| 2,048 | 16.2% | 46 | 24.1% |
| 4,096 | 18.7% | 23 | 23.4% |
| 8,192 | 32.3% | 11 | 23.8% |
| 16,384 | 27.5% | 5 | 21.1% |
| 32,768 | 22.8% | 2 | 23.2% |

The FLA release in the Hopper image refuses its fused gated delta backward on SM90. Halo’s baseline uses eager Torch at that call. The replacement computes the causal score gradient once per chunk and value head. A second Triton kernel reuses it across key tiles. FLA retains control of dispatch on other hardware.

## Measurement

Each checkout trained rank-16 attention LoRA on identical masked UltraChat rows. Each point has three fresh launches per side with the same seed. The timed window covers updates 3–8, including gradient clipping and AdamW. Per-step loss bands, mean-loss checks and input digests passed at every point. Each maximum batch has a recorded base OOM at the next integer batch.

The checkpoint was chosen after a pilot of one launch per side at 1,024 and 8,192 tokens, batch one, on three Qwen3.5 checkpoints without a reference row. Whole-step time fell 30.2% and 32.2% on 0.8B, 18.5% and 22.2% on 4B, and 20.3% and 14.8% on 27B. The sweep used 0.8B, which had the largest gain and the shortest launches. The pilot records are in `competition/artifacts/dense-sft/selection.json`.

The representative 8,192-token, batch-one command is in `competition/submission.yaml`. It runs from either clean checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. A cold rehearsal ran it three times on each checkout, alternating base and candidate, each launch with empty Hugging Face, Triton and CUDA caches and its corpus built in the same process. The six launches took 10.8 minutes. The candidate ran at 1.413× the base throughput, against a timing-noise margin of 4.7%, and median update times were 284 to 290 ms on the base and 198 to 202 ms on the candidate. Update 7 was slow in every cold launch, by 200 to 223 ms on both checkouts, and median scoring leaves it out. The median also leaves out a fast update: at five of the six maximum-batch points of the sweep, every launch on both checkouts had one update 765 to 962 ms faster than its median, so those five gains are lower under median scoring than under mean scoring. An earlier cold rehearsal of the mean-scored command, two launches per checkout, gave mean times of 351 and 348 ms on the base and 413 and 259 ms on the candidate, because one candidate launch had a 1.13 s update 8; that result is kept in `competition/artifacts/dense-sft/cold.json`. The complete sweep driver and pinned workload are in `scripts/benchmarks/qwen35-gdn/`. Raw rates, losses, timing samples, memory probes and logs are in `competition/artifacts/dense-sft/`.

The same point also ran through Halo’s own trainer: `scripts/training/sft.py`, unchanged on each checkout, under the kit’s `recording.py`, with the config in `scripts/benchmarks/qwen35-gdn/trainer-lora.yaml` and canonical rows built by the kit’s `data.py` (`scripts/benchmarks/qwen35-gdn/trainer-check.py`). It used the same model and LoRA targets, 8,192 tokens at batch one and 25 steps per launch, timed from step 6 as on a reference row, with three launches per checkout in one job. The candidate ran at 1.451× the base throughput (35,894 to 36,236 against 24,480 to 25,539 tokens per second), against a timing-noise margin of 5.7%. Batch digests matched, and the step-one loss, per-step loss band and mean-loss checks passed. Results and logs are in `competition/artifacts/dense-sft/trainer-check.json` and `trainer-check-logs.tar.gz`.

## Transfer and scope

On the released Qwen3.5-35B-A3B, one-rank LoRA on one H200 cut whole-step time by 13.1% at 1,024 tokens and 22.4% at 8,192 tokens, both at batch one. GDN accounted for 50.4% and 46.8% of eager step time. The 35B experiment had frozen base weights and no expert-parallel communication. The official 35B EP8 full-SFT row remains unmeasured.

Team lead @Microck. Track `opt-hf`, category `sft-step-time`, branch `opt/hf-hopper-gdn-bwd`. The kernel builds on Halo’s Torch arithmetic and FLA’s backend dispatcher. The fast path requires 128-wide half-precision key and value heads, FP32 gates and 64-token chunks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
