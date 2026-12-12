# Hopper Qwen3.5 fast path, fused GDN/attention kernels, and CUDA Graphs

Track `opt-hf`, SFT step time. Private sprint branch `opt/hf-qwen35-08b-v2` (fast-forwarding [`opt/hf-hopper-gdn-bwd`](https://github.com/Microck/halo/tree/opt/hf-hopper-gdn-bwd)). Team lead: @Microck.

The custom `Qwen/Qwen3.5-0.8B` workload reached **4.68x baseline throughput** on one H200, the geometric mean across all 12 SFT points (18,048.7 to 84,465.8 tokens/s/GPU, exact BF16). Both checkouts trained rank-16 attention and GDN LoRA on identical masked UltraChat rows. Each point ran three interleaved launches per side, scoring each launch by the median time of updates 3 through 8 (including gradient clipping and fused AdamW) and each point by the median of its three launches. Every point cleared its timing-noise margin and passed all data, parameter-count, step-one loss, per-step loss-band, and mean-loss checks. At every sequence length the next batch above the reported maximum exhausted base memory. [Per-point results](artifacts/dense-sft/result.json)

| Point | Base (tok/s) | Head (tok/s) | Gain | Head Peak | Mean-Loss Diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024 x 1 (batch1) | 4,873.1 | 58,362.7 | 11.98x | 4.4 GiB | 0.0102% |
| 1024 x 92 (max) | 18,945.0 | 108,749.6 | 5.74x | 123.9 GiB | 0.0011% |
| 2048 x 1 (batch1) | 9,987.2 | 77,504.6 | 7.76x | 6.5 GiB | 0.0245% |
| 2048 x 46 (max) | 19,727.6 | 106,749.1 | 5.41x | 123.9 GiB | 0.0103% |
| 4096 x 1 (batch1) | 17,975.3 | 86,787.0 | 4.83x | 9.7 GiB | 0.0094% |
| 4096 x 23 (max) | 19,584.3 | 102,759.6 | 5.25x | 123.9 GiB | 0.0027% |
| 8192 x 1 (batch1) | 27,163.9 | 88,233.1 | 3.25x | 16.1 GiB | 0.0118% |
| 8192 x 11 (max) | 20,377.3 | 96,128.0 | 4.72x | 123.8 GiB | 0.0049% |
| 16384 x 1 (batch1) | 29,160.9 | 81,102.8 | 2.78x | 28.8 GiB | 0.0174% |
| 16384 x 5 (max) | 17,607.3 | 85,981.5 | 4.88x | 122.9 GiB | 0.0045% |
| 32768 x 1 (batch1) | 25,345.9 | 67,355.7 | 2.66x | 54.3 GiB | 0.0064% |
| 32768 x 2 (max) | 25,906.1 | 70,687.9 | 2.73x | 106.0 GiB | 0.0072% |

## Method

1. **Tuned Hopper split-score GDN backward** ([gated_delta_backward.py](../halo/kernels/gated_delta_backward.py)): Preserves our Dec 3 split-score Triton backward that replaces FLA's Hopper eager fallback, tuned to `BK=64`, `num_warps=4`, `num_stages=2` (verified against `chunk_bwd_dqkwg_torch` with <= 3.8e-5 relative error).
2. **Fused Hopper Qwen3.5 kernels** ([qwen35_ops.py](../halo/kernels/qwen35_ops.py), [fused_linear_ce.py](../halo/kernels/fused_linear_ce.py)): Replaces host-syncing eager ops and PEFT FP32 activation upcasts with fused zero-centered residual+RMSNorm, zero-copy strided causal depthwise Conv1d+SiLU+QKV, zero-copy strided GDN RMSNorm-SiLU gating, fused QK-norm + partial RoPE directly in FlashAttention-3 layout, multi-output packed frozen-base LoRA projections (eliminating `SliceBackward0` zero-fills, copies, and adds), forward-state GDN caching with contiguous gate slices, and sync-free chunked linear cross-entropy (`BLOCK_V=8192`, optional valid-row compaction on >32k batches).
3. **ROI-ordered VRAM budgeting and full-step CUDA Graphs** ([qwen3_5_fast.py](../halo/models/families/qwen3_5_fast.py), [cuda_graph_step.py](../halo/kernels/cuda_graph_step.py)): Installed automatically from `apply_fla_launch_options` so both `dense-measure.py` and Halo's unchanged `scripts/training/sft.py` inherit it. Budgets H200 VRAM per layer (keeping MLPs non-recomputed first, then caching GDN forward states) to run all 18 GDN and 6 Full-Attention layers with zero gradient checkpointing even at 94,208 tokens while reducing peak VRAM from 137.5 GiB to 123.9 GiB. For <= 32,768 tokens, captures `(fwd_graph, bwd_graph)` on a shared memory pool after three side-stream `autograd.grad` warmups to remove the ~180 ms host dispatch floor.
4. **Exact BF16 precision**: Row-wise FP8 (`torch._scaled_mm`) was prototyped and rejected because 32,768-token mean-loss drift reached 0.734% (above the 0.50% limit). All shipped linear layers stay in exact BF16.

## Verification and measurement limits

- **Loss and gradient parity**: Across all 12 sweep points, the largest mean-loss difference over updates 2 through 8 was 0.0245% (at 2048 x 1, 20x below the 0.50% ceiling) and the largest step-one loss difference was 0.1742% (at 1024 x 1, vs 1.00% limit).
- **Halo SFT trainer check**: Running unchanged `scripts/training/sft.py` for 25 steps across three interleaved repeats at 8192 x 1 reached **3.51x** (22,917.1 to 80,463.1 tokens/s/GPU, mean-loss diff 0.0109%, all checks passed). [Trainer check](artifacts/dense-sft/trainer-check.json)
- **Cold reproduction rehearsal**: Six interleaved empty-cache launches of the manifest command at 8192 x 1 reached **3.44x** (25,870.6 to 89,092.9 tokens/s/GPU, `pass=True`) in 13.51 minutes total (112.4 to 140.5 s per head launch, 131.6 to 152.6 s per base launch; roughly 110 s per launch is UltraChat streaming download and tokenization). [Cold rehearsal](artifacts/dense-sft/cold-median.json)
- **Allocator variance on base max-batch points**: Under `PYTORCH_ALLOC_CONF=expandable_segments:True`, base sat near the 139.8 GiB H200 ceiling (137.5 GiB peak) on 1024 x 92 through 16384 x 5 with higher repeat variance (noise margins up to 10.27%) and 17.6k to 20.4k tokens/s, while head held 86.0k to 108.7k tokens/s at 122.9 to 123.9 GiB peak.
- **Historical transfer and selection receipts**: Earlier Dec 3-4 receipts on the GDN backward alone remain in [selection.json](artifacts/dense-sft/selection.json) and [transfer-35b.json](artifacts/dense-sft/transfer-35b.json) (13.1% and 22.4% whole-step reduction on `Qwen/Qwen3.5-35B-A3B` one-rank LoRA; full EP8 SFT remains unmeasured).

## Reproduction

Read the command from the submission checkout and run it from either checkout for the 8,192-token, batch-one point inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

```bash
# From the submission checkout
repro=$(python -c 'import yaml; print(yaml.safe_load(open("competition/submission.yaml"))["run"]["command"])')
# In the checkout to measure
bash -c "$repro"
```

## Platforms used

- **Modal**: Ran all single-GPU H200 profiling, Triton kernel iteration, the 3-repeat x 12-point interleaved paired sweep, the 6-launch empty-cache cold rehearsal, and the 3-repeat Halo SFT trainer check inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, with a Modal Volume caching model weights, pinned UltraChat tokens, and run artifacts.
- **Lovable**: Generated and hosts the interactive results explorer site linking measured points to their source files. [Results page](https://white-halo-results-atlas.lovable.app/opt-hf).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
