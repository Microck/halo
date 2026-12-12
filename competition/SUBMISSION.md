# Submission

## Track

- Track: `opt-mistral`
- Model: `axolotl-ai-co/Mistral-Small-4-119B-2603-BF16`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `mistral-small-4-sft-ep8`
- Best-use tracks: `modal`
- Team lead: `@Microck`
- Branch of the public fork that holds the final code: `opt/mistral-small4-sft`

## What changed and why

This submission speeds up full 36-layer `Mistral-Small-4-119B` EP8 LoRA SFT on 8x NVIDIA H200 GPUs while keeping exact batch digests and tight loss parity. In `halo/kernels/hopper_fp8.py` and `halo/distributed/expert_parallel/families/mistral4.py`, frozen BF16 expert banks and shared-expert linears pre-quantize once into Hopper FP8 forward and backward weight packs (`torch._scaled_grouped_mm` and `torch._scaled_mm`) and release the redundant ~30 GiB/GPU BF16 storage (reconstructed on demand by a `state_dict` hook). In `halo/optimizers/adamw_bf16.py`, adding Hopper `(9, 0)` to `_MULTI_TENSOR_LAUNCH_CAPABILITIES` batches all 360 BF16 LoRA tensors into 2 Triton launches instead of 360, cutting optimizer step time from ~99.5 ms to ~1 ms per step with identical PTX math. In `halo/models/families/mistral4.py`, a registered Mistral4 runtime path wires FlashAttention-3 MLA dispatch, cached YaRN/Llama4 attention scaling, fused RMSNorm/RoPE, and valid-token-filtered chunked LM-head cross-entropy (`chunk_size=2048`) that drops ignored prompt tokens before the 131k-vocab projection and removes the full logits allocation. Finally, `AutoEPCheckpointingCallback` in `halo/callbacks/gradient_checkpointing_plan.py` clears Step-1 freed allocator cache before the Step-2 `StepMemoryProbe` and relaxes gradient checkpointing (`every_n_layers=0` at 1k to 4k, `every_n_layers=8` at 8k) within a safe H200 memory budget.

## Result

Headline (`seq 4k, batch 1`, 8x NVIDIA H200, full 36-layer `axolotl-ai-co/Mistral-Small-4-119B-2603-BF16` rev `7918b06c0799750ce522f949bcc97dff2dca632a`, EP8 LoRA `r=32`, `alpha=64`, seed `42`, `3` interleaved paired repeats, `25` steps per launch with steps `6-25` timed via `recording.py`): **`5,779.9` -> `10,737.1 tok/s/gpu` (`1.8577x`)**. Across `1k` to `16k` (all 5 points at 3 interleaved repeats), geometric mean speedup is **`1.6548x`**; across all 6 sequence lengths (`1k` to `32k`, all 6 points at 3 interleaved repeats), geometric mean speedup is **`1.5523x`**. Full per-repeat receipts live in `competition/artifacts/sweep_report.json`, and a verbatim clean-checkout cold rehearsal of `run.command` (`git archive HEAD` with `PYTHONPATH` unset, `25/25` steps, `10,760.0 tok/s/gpu` steady median, `59.18 GiB` peak allocated, HF revision fallback verified) is recorded in `competition/artifacts/cold_rehearsal.json`.

| Point | Repeats | Base (`tok/s/gpu`) | Head (`tok/s/gpu`) | Speedup | Peak Alloc (Base -> Head) | Step-1 Loss Diff | Loss Mean Diff | Parity Checks |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `seq 1k, batch 1` | 3 | 1,544.8 | 2,988.4 | **1.9345x** | 36.73 -> 42.36 GiB | 0.276% | 0.052% | Pass (digests, step1, band, mean) |
| `seq 2k, batch 1` | 3 | 3,026.9 | 6,025.2 | **1.9905x** | 39.04 -> 48.75 GiB | 0.195% | 0.074% | Pass (digests, step1, band, mean) |
| `seq 4k, batch 1` | 3 | 5,779.9 | 10,737.1 | **1.8577x** | 43.68 -> 59.26 GiB | 0.527% | 0.001% | Pass (digests, step1, band, mean) |
| `seq 8k, batch 1` | 3 | 7,673.9 | 11,518.4 | **1.5010x** | 53.09 -> 78.14 GiB | 0.234% | 0.022% | Pass (digests, step1, band, mean) |
| `seq 16k, batch 1` | 3 | 6,975.7 | 8,061.2 | **1.1556x** | 71.76 -> 63.53 GiB | 0.007% | 0.148% | Pass (digests, step1, band, mean) |
| `seq 32k, batch 1` | 3 | 5,614.2 | 6,330.2 | **1.1275x** | 109.07 -> 92.55 GiB | 0.238% | 0.011% | Pass (digests, step1, band, mean) |

## Platforms used

All staging, unit testing, profiling, and benchmarking ran on **Modal** using the official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container image and a persistent Modal Volume v2:

- **Modal CPU containers + Volume v2:** One-time download of the 222 GiB BF16 `Mistral-Small-4-119B` checkpoint, generation of all 6 canonical UltraChat packed datasets via `scripts/benchmarks/reference/data.py`, and execution of Halo's CPU and Triton SM90 PTX unit test suites (`205 passed, 0 failed`).
- **Modal 1x NVIDIA H200:** Synthetic 4-layer `Mistral-Small-4` kernel prototyping, grouped GEMM / LM-head microbenchmarking, and 25-step parity checks before scaling to 8 GPUs.
- **Modal 8x NVIDIA H200:** Full 36-layer TorchProfiler diagnosis (which surfaced the 99.5 ms/step `AdamWBF16` single-tensor SM90 bottleneck and the 30 GiB duplicate BF16 footprint) and the paired interleaved base-vs-head sweep across `1k` to `32k`.

## How to reproduce

```bash
python3 -c 'import os, pathlib, subprocess, sys, yaml; root = os.environ.get("REF_ROOT", "/tmp/halo-ref"); pathlib.Path(root).mkdir(parents=True, exist_ok=True); data = f"{root}/data/mistral-small-4-sft-ep8/s4096/halo"; pathlib.Path(data).is_dir() or subprocess.run([sys.executable, "scripts/benchmarks/reference/data.py", "mistral-small-4-sft-ep8", f"--root={root}", "--seq=4096"], check=True); cfg = yaml.safe_load(pathlib.Path("scripts/benchmarks/reference/configs/mistral-small-4-sft-ep8.yaml").read_text()); model = os.environ.get("REF_MISTRAL4_BF16", "axolotl-ai-co/Mistral-Small-4-119B-2603-BF16"); cfg.update(model_name_or_path=model, dataset=data, max_length=4096, per_device_train_batch_size=1, max_steps=25, output_dir="/tmp/mistral4_lora_ep8_out", overwrite_output_dir=True, use_peft=True, lora_r=32, lora_alpha=64, lora_target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)", fp32_experts=False, fp32_non_ep_params=False, fp32_grad_reduce=True, learning_rate=1e-4); (not os.path.isdir(model)) and cfg.update(model_revision="7918b06c0799750ce522f949bcc97dff2dca632a"); pathlib.Path("/tmp/mistral4_lora_ep8.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))' && PYTHONPATH="${PWD}${PYTHONPATH:+:$PYTHONPATH}" HALO_EP_SHARED_OVERLAP=1 torchrun --nproc_per_node=8 scripts/training/sft.py /tmp/mistral4_lora_ep8.yaml
```

Needs 8x NVIDIA H200 GPUs on one node running `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Takes about 2.2 minutes per launch once the BF16 checkpoint and canonical `s4096` dataset are cached locally.

## What it builds on

Nothing beyond Halo's `db5cca3f2f529557a50dc9c76d116469dfbbdb32` base commit and the libraries preinstalled in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- Stock full-parameter SFT of `Mistral-Small-4-119B` OOMs on 8x H200 (141 GiB), so measurements use EP8 LoRA (`r=32`) on all five `language_model` MLA projections.
- Frozen-weight FP8 grouped GEMM applies to frozen BF16 expert banks on Hopper (SM90) GPUs; trainable expert weights fall back cleanly to standard BF16 grouped GEMM.
- At `16k` and `32k`, per-layer activation memory keeps `AutoEPCheckpointingCallback` at `every_n_layers=1`, trading higher throughput for 8.23 to 16.52 GiB lower peak allocated VRAM while still speeding up step time by `1.13x` to `1.16x`.
- `batch > 1` max-batch points were not swept within the available compute allocation.

## Acknowledgment

- Rules read and accepted by: @Microck, 2026-12-03
