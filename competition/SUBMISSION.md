# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Best-use tracks: modal, nebius
- Team lead: @Microck
- Branch of the public fork that holds the final code: ft/nemotron-nano-sprint

## What changed and why

I post-trained `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` with 1-GPU Halo 1.3.0 LoRA SFT on **IncidentPatch**, a deterministic executable-verifier task where the model diagnoses multi-service incident traces and synthesizes minimal, guardrail-safe configuration patches (or provably escalates unpatchable failures). Training uses a regex LoRA target pattern (`.*(q_proj|k_proj|v_proj|o_proj|in_proj|up_proj|down_proj)$`) that works on unmodified Halo 1.3.0 for dense `nemotron_h` while keeping the 66 MB adapter directly loadable in stock PEFT and `vllm --enable-lora`. Mixing 880 verified IncidentPatch traces (with Nebius-phrased incident alert narratives on 60% of train/dev/test items) and 270 self-distilled base-model `<think>` replay anchors prevents reasoning collapse while teaching topological RPS calculation, error-trace root-cause isolation, and side-effect checking.

## Result

Paired 3-seed vLLM 0.32.0 evaluation (base vs LoRA adapter on the same 1x H200 server, `--mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3`, `temperature=0.6`, `top_p=0.95`, `max_tokens=3072`, seeds `1, 2, 3`, 960 paired calls per arm; Halo LoRA `r=32`, `alpha=64`, `max_length=8192`, `packing=true`, `grad_accum=2`, 200 steps, `lr=1e-4`, `seed=42`):

- **Combined held-out strict pass (320 items x 3 seeds):** `27.71% -> 62.71%` (`+35.00pp`; truncation `0.73% -> 0.0%`)
- **Organizer-fresh unseen families (160 items x 3 seeds):** `35.83% -> 80.00%` (`+44.17pp`, 95% CI `[+38.12, +50.42]`, `0.0%` truncation)
  - `CONCURRENCY_DEADLOCK_CAP`: `0.00% -> 72.50%` | `ESCALATE_EXTERNAL_OUTAGE`: `80.83% -> 88.33%` | `INBOUND_CONN_SATURATION`: `27.50% -> 75.83%` | `KEEPALIVE_THRASH`: `35.00% -> 83.33%`
- **Held-out test unseen families (160 items x 3 seeds):** `19.58% -> 45.42%` (`+25.83pp`, 95% CI `[+19.37, +32.29]`, `0.0%` truncation)
  - `CIRCUIT_BREAKER_HAIRTRIGGER`: `21.67% -> 59.17%` | `COMPOUND_CASCADE`: `0.83% -> 20.83%` | `ESCALATE_CAPACITY_CEILING`: `35.00% -> 44.17%` | `MEMORY_BATCH_OOM`: `20.83% -> 57.50%`
- **General capability controls:** GSM8K (`n=200`) `95.5% -> 95.0%` (`-0.50pp`); deterministic IFEval (`n=120`) `97.5% -> 97.5%` (`+0.00pp`)
- **No-replay ablation (task-only SFT on same server):** held-out test `23.12%` (`+3.54pp`), organizer-fresh `60.83%` (`+25.00pp`), GSM8K `61.5%` (`-34.00pp`), IFEval `67.5%` (`-30.00pp`)
- **Cold clean-checkout rehearsal (1x H200, empty HF cache):** training `9.51 min` (`570.7s`); paired 3-seed eval `9.46 min` (`567.9s`) reproducing `47.92%` (`+27.92pp`) test, `77.92%` (`+40.83pp`) fresh, `95.0%` (`+0.00pp`) GSM8K, and `98.33%` (`+0.00pp`) IFEval.

## Platforms used

- **Modal:** Ran all 1x H200 workloads in the official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and `vllm-0.32.0-1.3.0` containers, including LoRA SFT training, base replay-anchor self-distillation, paired 3-seed vLLM evaluations, and cold clean-checkout training/evaluation rehearsals.
- **Nebius Token Factory:** Called `Qwen/Qwen3-30B-A3B-Instruct-2507` to generate realistic SRE incident alert narratives around deterministic fixtures on 60% of train, dev, and test items (`702/702` passed strict non-leakage validation; zero ground-truth labels or configs modified).

## How to reproduce

```bash
bash -lc 'python3 -c "from huggingface_hub import snapshot_download; snapshot_download(\"Microck/halo-incident-patch-nemotron\", repo_type=\"dataset\", revision=\"8c8e86ed5075bb71f6853d057a1deead5f08da1a\", local_dir=\"/tmp/incident-patch-data\")" && PYTHONPATH="$PWD" python scripts/training/sft.py examples/sft/nemotron_h/nemotron-3-nano-4b-incident-patch-lora.yaml'
```

Requires 1x H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`9.5 min` cold). Paired 3-seed evaluation + controls (`finetune.eval_command` in `competition/submission.yaml`) runs in `9.5 min` cold on 1x H200 inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.

## What it builds on

- Base model: [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)
- General math replay and control benchmark: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)

## Limits

- `COMPOUND_CASCADE` (`20.83%` primary, `28.33%` cold) and `ESCALATE_CAPACITY_CEILING` (`44.17%` primary, `42.50%` cold) still exhibit residual single-key template bias and missed hard `pool_size` ceilings on unseen multi-path graphs.
- IncidentPatch verifies against a deterministic microservice fault simulator rather than live production telemetry clusters.

## Acknowledgment

- Rules read and accepted by: @Microck, 2026-12-03
