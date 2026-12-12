# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: `firecrawl`, `baseten`, `modal`
- Team lead: @Microck
- Branch of the public fork that holds the final code: `ft/meta-glimmer-sprint`

## What changed and why

`SpecCode-RFC` trains `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`) to synthesize self-contained Python 3 RFC/W3C compliance validators and exact minimum-cost RFC 6902 patchers from live-scraped protocol specifications and dated amendment rules. Every generated program is executed in an isolated sandbox against 24 hidden adversarial unit tests covering Python `bool`-as-`int` type traps, half-open amendment date boundaries, vacuous conditionals, input immutability, and coupled multi-field optimal repair cost.

Using Halo 1.3.0 LoRA SFT (`r=32`, `alpha=64`, `lr=3e-5`, `max_length=5632`, language-model projections only with vision tower frozen), 320 compacted `SpecCode-RFC` training items across 8 specification families were paired 1:1 with 320 verified on-policy `Muse-Glimmer-30B` general replay traces (`160` GSM8K train + `160` MMLU `auxiliary_train`, zero overlap with test splits). On-policy replay eliminated the reasoning-length collapse seen with terse human-only replay (which had dropped GSM8K by 5 to 7pp and MMLU by 8 to 9pp on dev) while lifting unseen-specification strict pass rates by +39 to +79pp.

## Result

Headline metric: `SpecCode-RFC` held-out `test` strict pass rate (all 24/24 hidden unit tests passing) rose from **38.67%** (base) to **78.00%** (tuned, **+39.33pp**, 95% paired bootstrap CI `[+30.67, +47.56]`).

Conditions: 1x NVIDIA H200, vLLM 0.32.0 (`bfloat16`, `max_model_len=8192`, `enable_lora=True`), Muse Glimmer reasoning-effort template (`reasoning_effort=low`), `temperature=0.15`, `top_p=0.95`, `max_tokens=5120`, 3 seeds (`42, 101, 2026`), paired single-engine evaluation.

| Split | Base | Tuned (Primary) | Delta (95% CI) | Baseten Ablation Arm B |
| :--- | :---: | :---: | :---: | :---: |
| Held-out `test` (150 x 3; HTTP/2, ACME, Fetch/CORS) | 38.67% | **78.00%** | +39.33pp `[+30.67, +47.56]` | 76.89% (`+38.22pp`) |
| Fresh families `fresh` (150 x 3; CSP3, DoH, HTTP Sig) | 32.89% | **95.78%** | +62.89pp `[+57.33, +68.00]` | 82.89% (`+50.00pp`) |
| Counterfactual `swap` both-pass (60 pairs x 3) | 11.67% | **91.11%** | +79.44pp `[+72.22, +85.56]` | 77.78% (`+66.11pp`) |
| Dev selection split (120 x 1, seed 42; HSTS, OAuth) | 37.50% | **93.33%** | +55.83pp `[+45.83, +65.00]` | 89.17% (`+51.67pp`) |
| Control `GSM8K` test (150 x 3) | 97.78% | **97.56%** | -0.22pp `[-1.11, +0.67]` | 97.11% (`-0.67pp`) |
| Control `MMLU` test (150 x 3, 5 subjects) | 81.34% | **79.11%** | -2.22pp `[-4.67, +0.22]` | 81.33% (`0.00pp`) |

Format compliance on tuned outputs reached 100.00% with 0 length truncations across all 3 seeds on `test`, `fresh`, and `swap`. A 100-random-row audit (`competition/artifacts/audit_100.json`) verified 100/100 training rows pass execution checks with 0 cross-split family or JSON Pointer schema leaks.

## Platforms used

- **Firecrawl (`firecrawl`):** Scraped 16 live public IETF RFC and W3C specification documents via Firecrawl v2 (`ft_meta/harvest_specs.py`), producing a SHA-256 URL and permissive-license ledger (`ft_meta/corpus/spec_sources.json`) and cleaned normative excerpts partitioned disjointly across train (8 specs), dev (2 specs), test (3 specs), and fresh (3 specs).
- **Baseten (`baseten`):** Screened 320 `train_pool` tasks across three frontier Baseten Model APIs (`deepseek-ai/DeepSeek-V4.1-Flash`: 27.10% strict; `openai/gpt-oss-120b`: 1.87% strict; `meta-models/muse-spark-open`: 50.00% strict; 236/320 semantic hard negatives at 97.2% format compliance, `competition/artifacts/baseten_receipts.json`) to calibrate benchmark difficulty against strong open models, extract a real engineering failure taxonomy, and run a matched 640-row controlled ablation (Arm B) against uniform selection (Arm A).
- **Modal (`modal`):** Executed all 1x NVIDIA H200 workloads using Halo's official `hopper-1.3.0` and `vllm-0.32.0-1.3.0` containers: base model caching, on-policy general replay generation, matched Arm A / Arm B Halo LoRA SFT runs, single-engine paired 3-seed vLLM evaluations, and clean-checkout cold rehearsals (`competition/artifacts/cold_rehearsal.json`).

## How to reproduce

Training (`run.command`, 1x NVIDIA H200, 29 minutes for full 2 epochs / 80 steps; clean-checkout 2-step smoke verified in 141s):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py ft_meta/configs/muse-glimmer-30b-speccode-lora.yaml
```

Evaluation (`finetune.eval_command`, 1x NVIDIA H200; clean-checkout seed-42 `test` reproduction verified 38.00% -> 78.00% in 10.4 minutes):

```bash
python -m ft_meta.speccode_eval \
  --hf-dataset Microck/speccode-rfc-dataset \
  --splits test,fresh,swap,control_gsm8k,control_mmlu \
  --out-dir outputs/speccode_eval \
  --adapter tuned=Microck/muse-glimmer-30b-speccode-rfc-lora \
  --arms base,tuned \
  --seeds 42,101,2026 \
  --reasoning-effort low \
  --temperature 0.15 \
  --max-tokens 5120
```

## What it builds on

- `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- `openai/gsm8k` (MIT) and `cais/mmlu` (MIT) for zero-overlap general-capability controls and train-only on-policy replay
- Public IETF RFC (`rfc-editor.org`) and W3C (`w3.org/TR/`) specifications recorded in `ft_meta/corpus/spec_sources.json`

## Limits

- Scope is text-only Python 3 standard-library compliance validator and RFC 6902 patch synthesis up to 5120 completion tokens; vision layers remain frozen and multimodal inputs were not modified.
- Held-out `w3c_fetch_cors` (60.67%) and `rfc9113_http2` (73.33%) remain harder than `rfc8555_acme` (100.00%).
- In the matched Baseten Arm B ablation, appending explicit defect-guard paragraphs preserved MMLU at 0.00pp delta (81.33% vs 81.34% base) and beat Arm A on `w3c_fetch_cors` (70.67% vs 60.67%), but reduced `fresh` (82.89% vs 95.78%) and `swap` (77.78% vs 91.11%) generalization due to longer reasoning traces and 4 length truncations.

## Acknowledgment

- Rules read and accepted by: @Microck, 2026-12-03
