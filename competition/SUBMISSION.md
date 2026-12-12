# Qwen3.5 gated delta backward on Hopper

Track `opt-hf`, SFT step time. Public-fork branch [`opt/hf-hopper-gdn-bwd`](https://github.com/Microck/halo/tree/opt/hf-hopper-gdn-bwd). Team lead: @Microck.

The custom `Qwen/Qwen3.5-0.8B` workload reached **1.30x baseline throughput** on one H200, the geometric mean over 12 points (20,058.7 to 26,066.5 tokens/s/GPU). Both checkouts trained rank-16 attention LoRA on identical masked UltraChat rows. Each point used three launches per side. The score used each launch’s median time for updates 3 through 8, including gradient clipping and AdamW. Every point cleared its timing-noise margin and passed the data and loss checks. At each length the next batch above the reported maximum exhausted base memory. [Per-point results](artifacts/dense-sft/rescored.json)

Flash Linear Attention (FLA) disabled its fused gated delta backward on Hopper, so Halo used eager Torch. The replacement computed the causal score gradient once per chunk and value head, then reused it across key tiles. It reused Halo’s Torch arithmetic and FLA’s backend dispatcher. The fast path required 128-wide half-precision heads, FP32 gates and 64-token chunks.

## Measurement limits

The [measurement loop](../scripts/benchmarks/qwen35-gdn/dense-measure.py#L54-L88) ran eight updates. The first update includes cold compilation. Model loading precedes the update timer. For updates 2 through 8, the largest relative difference in mean loss was below 0.0111%, at 2,048 tokens and batch one. The separate trainer check ran 25 steps.

The sweep originally scored mean update time and gave 1.307x. Rescoring the same samples by median excluded a fast update in every launch at five of the six maximum batches, reducing those gains. These updates were 765 to 962 ms faster than their launch medians. The checkpoint was selected after a pilot across model sizes. [Sweep samples](artifacts/dense-sft/result.json) · [Checkpoint selection](artifacts/dense-sft/selection.json)

An earlier mean-scored rehearsal had a slower candidate launch. Its last update took 1.127 seconds. In the median-scored rehearsal update 7 was 200 to 223 ms slower than the launch medians on both checkouts. The six launches took 10.8 minutes altogether, each with empty caches. Halo’s unchanged trainer also showed a gain at the representative point. [Earlier rehearsal](artifacts/dense-sft/cold.json) · [Cold timings](artifacts/dense-sft/cold-median.json) · [Trainer check](artifacts/dense-sft/trainer-check.json)

On Qwen3.5-35B-A3B, rank-16 attention LoRA on one H200 in one process cut whole-step time by 13.1% at 1,024 tokens and 22.4% at 8,192, both at batch one. The base weights were frozen and there was no expert-parallel communication. The official full-SFT row with 8-way expert parallelism (EP8) remained unmeasured. [Transfer measurement](artifacts/dense-sft/transfer-35b.json)

## Reproduction

Read the command from the submission checkout. Run it from either checkout for the 8,192-token, batch-one point.

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for this [manifest](submission.yaml) command.

```bash
# From the submission checkout
repro=$(python -c 'import yaml; print(yaml.safe_load(open("competition/submission.yaml"))["run"]["command"])')
# In the checkout to measure
bash -c "$repro"
```

## Platforms used

- Lovable generated the results site from two build prompts (the site, then the explorer) and hosts it. Its interactive explorer shows this entry's 12 measured points, each linked to its source file. [Results page](https://white-halo-results-atlas.lovable.app/opt-hf).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
