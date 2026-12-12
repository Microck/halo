# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Best-use tracks: modal, nebius
- Team lead: @Microck
- Branch of the public fork that holds the final code: ft/nemotron-nano-sprint

## What changed and why

I post-trained `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` with 1-GPU Halo 1.3.0 LoRA SFT on **IncidentPatch**, a deterministic executable-verifier task where the model diagnoses multi-service incident traces and synthesizes minimal, guardrail-safe configuration patches (or provably escalates unpatchable failures). Training uses a regex LoRA target pattern (`.*(q_proj|k_proj|v_proj|o_proj|in_proj|up_proj|down_proj)$`) that works on unmodified Halo 1.3.0 for dense `nemotron_h` while keeping the 66 MB adapter directly loadable in stock PEFT and `vllm --enable-lora`. Mixing 880 verified IncidentPatch traces across 11 train-only families (with balanced guardrail-ceiling proofs, explicit numeric inequality checks, generalized cross-service pool/connection coupling, non-binding `max_connections` controls, and Nebius-phrased incident alert narratives on 60% of train/dev/test items) with 270 self-distilled base-model `<think>` replay anchors prevents reasoning collapse while driving strong generalization to unseen fault families and topologies.

## Result

Paired 3-seed vLLM 0.32.0 evaluation (base vs LoRA adapter on the same 1x H200 server, `--mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3`, `temperature=0.6`, `top_p=0.95`, `max_tokens=3072`, seeds `1, 2, 3`, 960 paired calls per arm; Halo LoRA `r=32`, `alpha=64`, `max_length=8192`, `packing=true`, `grad_accum=2`, 200 steps, `lr=1e-4`, `seed=42`):

- **Combined held-out strict pass (320 items x 3 seeds):** `27.71% -> 73.33%` (`+45.62pp`; truncation `1.15% -> 0.0%`)
- **Organizer-fresh unseen families (160 items x 3 seeds):** `35.62% -> 83.12%` (`+47.50pp`, 95% CI `[+40.21, +54.58]`, `0.0%` truncation)
  - `CONCURRENCY_DEADLOCK_CAP`: `0.00% -> 85.83%` | `ESCALATE_EXTERNAL_OUTAGE`: `80.83% -> 82.50%` | `INBOUND_CONN_SATURATION`: `25.00% -> 85.83%` | `KEEPALIVE_THRASH`: `36.67% -> 78.33%`
- **Held-out test unseen families (160 items x 3 seeds):** `19.79% -> 63.54%` (`+43.75pp`, 95% CI `[+37.08, +50.21]`, `0.0%` truncation)
  - `CIRCUIT_BREAKER_HAIRTRIGGER`: `17.50% -> 67.50%` | `COMPOUND_CASCADE`: `0.83% -> 35.83%` | `ESCALATE_CAPACITY_CEILING`: `33.33% -> 86.67%` | `MEMORY_BATCH_OOM`: `27.50% -> 64.17%`
- **General capability controls:** GSM8K (`n=200`) `95.5% -> 95.5%` (`+0.00pp`); deterministic IFEval (`n=120`) `97.5% -> 100.0%` (`+2.50pp`)
- **No-replay ablation (verified under the same 23.5% replay mechanism on task-only SFT):** held-out test `23.12%` (`+3.54pp`), organizer-fresh `60.83%` (`+25.00pp`), GSM8K `61.5%` (`-34.00pp`), IFEval `67.5%` (`-30.00pp`)
- **Cold clean-checkout rehearsal (1x H200, empty HF cache, scoring freshly cold-retrained `checkpoint-200`):** training `9.20 min` (`551.7s`); paired 3-seed eval `8.90 min` (`533.8s`) reproducing **`78.02%` combined (`+49.69pp`)** (`73.75%` / `+53.12pp` test, `82.29%` / `+46.25pp` fresh, `96.5%` / `+2.00pp` GSM8K, `99.17%` / `+0.00pp` IFEval, `0.0%` truncation).

## Platforms used

- **Modal:** Ran all 1x H200 workloads in the official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and `vllm-0.32.0-1.3.0` containers, including LoRA SFT training, base replay-anchor self-distillation, paired 3-seed vLLM evaluations, and cold clean-checkout training/evaluation rehearsals.
- **Nebius Token Factory:** Called `Qwen/Qwen3-30B-A3B-Instruct-2507` to generate realistic SRE incident alert narratives around deterministic fixtures on 60% of train, dev, and test items (`100%` passed strict non-leakage validation; zero ground-truth labels or configs modified).

## How to reproduce

```bash
bash -lc 'python3 -c "from huggingface_hub import snapshot_download; snapshot_download(\"Microck/halo-incident-patch-nemotron\", repo_type=\"dataset\", revision=\"c6634ece11a07e38f0013c65370d1231e7847d67\", local_dir=\"/tmp/incident-patch-data\")" && PYTHONPATH="$PWD" python scripts/training/sft.py examples/sft/nemotron_h/nemotron-3-nano-4b-incident-patch-lora.yaml'
```

Requires 1x H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`9.2 min` cold). Paired 3-seed evaluation + controls (`finetune.eval_command` in `competition/submission.yaml`) runs in `8.9 min` cold on 1x H200 inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.

## What it builds on

- Base model: [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)
- General math replay and control benchmark: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)

## Limits

- `COMPOUND_CASCADE` (`35.83%` primary, `59.17%` cold rehearsal) remains the hardest unseen 2-key family on multi-path graphs under `temperature=0.6` sampling.
- IncidentPatch verifies against a deterministic microservice fault simulator rather than live production telemetry clusters.

## Acknowledgment

- Rules read and accepted by: @Microck, 2026-12-03
