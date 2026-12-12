# Muse Glimmer decoder step time

Track `opt-meta`, `meta-models/Muse-Glimmer-30B`, SFT step time, Modal and Lovable best use. Public-fork branch [`opt/meta-glimmer-fused-kernels`](https://github.com/Microck/halo/tree/opt/meta-glimmer-fused-kernels). Team lead: @Microck.

Throughput on the Muse Glimmer LoRA reference row rose from **2,296.8 to 2,785.9 tokens/s/GPU** on one H200, a 1.21x gain. Each figure is the geometric mean over the row points that fit on both checkouts. Both checkouts used seed 42 and three repeats per point. The row lists 12 points: batch one and the largest batch that fits, at six sequence lengths. Nine distinct shapes fit. At 16,384 tokens, batch one was also the largest batch. At 32,768 tokens, both checkouts ran out of memory even at batch one. [Sweep](artifacts/muse-glimmer-h200-sweep.json)

Triton fused centered RMSNorm with the decoder’s residual additions and pre-MLP normalization. The backward pass combined the residual gradients and preserved activation rounding at their junction. Other kernels normalized decoder inputs, queries and keys and computed the SiLU gate product. The change reused no third-party work beyond the track baseline.

## Scope and gradient checks

The kernels supported a single GPU with float32 or bfloat16. The decoder norms required frozen weights. Other cases used stock code. Full norm fine-tuning, multi-GPU layouts and float16 remained unmeasured.

The reference kit compared batch digests and losses. It did not compare gradients. The first-step gradient norm differed at six of nine shapes, including 4.3 for base and 1.1 for fused at 16,384 tokens and batch one. Mean losses and median gradient norms agreed over 25 steps. The CPU test exercised only the fallback, and the GPU parity tests used small random inputs.

Hugging Face Jobs ran the model-scale gradient check on an H200 after a CPU setup check.

At model scale the fused gradients were closer to the reference at every tested shape with dropout on or off. Neither bfloat16 path matched the fp32 reference, whose attention core also used bfloat16. [Gradient comparison](artifacts/gradient-parity-model-scale.md)

## Reproduction

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for this [manifest](submission.yaml) command. Run it once in the base checkout and once in the submission checkout to compare one point.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

From an empty Hub cache and scratch root, four launches alternating base and submission took 660 seconds in total. [Cold-run measurements](artifacts/muse-glimmer-h200-cold.json)

## Platforms used

- Modal staged the model and data on CPU, then ran the [reference command](../scripts/benchmarks/reference/compare.py) on one H200 from the mounted checkout. The [full sweep](artifacts/muse-glimmer-h200-sweep.json) took 14,610.2 seconds. The [four cold launches](artifacts/muse-glimmer-h200-cold.json) were a separate job.
- Lovable generated the results site from two build prompts (the site, then the explorer) and hosts it. Its interactive explorer shows this entry's 9 measured points, plus 1 that did not fit, each linked to its source file. [Results page](https://white-halo-results-atlas.lovable.app/opt-meta).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
