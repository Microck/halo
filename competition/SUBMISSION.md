# Muse Glimmer decoder step time

Track `opt-meta`, `meta-models/Muse-Glimmer-30B`, SFT step time, Modal and Lovable best use. Public-fork branch [`opt/meta-glimmer-fused-kernels`](https://github.com/Microck/halo/tree/opt/meta-glimmer-fused-kernels). Team lead: @Microck.

Throughput on the Muse Glimmer LoRA reference row rose from **2,296.8 to 2,785.9 tokens/s/GPU** on one H200. Both checkouts used seed 42 and three repeats per point. Nine distinct shapes fit across the 12 entries. At 16,384 tokens, batch one was also the maximum. At 32,768 tokens, both checkouts ran out of memory even at batch one. [Sweep](artifacts/muse-glimmer-h200-sweep.json)

Triton fused centered RMSNorm with the decoder’s residual additions and pre-MLP normalization. The backward pass combined the residual gradients and preserved activation rounding at their junction. Other kernels normalized decoder inputs, queries and keys and computed the SiLU gate product. The change reused no third-party work beyond the track baseline.

## Scope and gradient checks

The kernels supported a single GPU with float32 or bfloat16. The decoder norms required frozen weights. Other cases used stock code. Full norm fine-tuning, multi-GPU layouts and float16 remained unmeasured.

The kit compared batch digests and losses. It did not compare gradients. The first-step gradient norm differed at six of nine shapes, including 4.3 for base and 1.1 for fused at 16,384 tokens and batch one. Mean losses and median gradient norms agreed over 25 steps. The CPU test exercised only the fallback, and the GPU parity tests used small random inputs.

Hugging Face Jobs ran the model-scale gradient check on an H200 after a CPU setup check. The entry claimed Modal and Lovable best use.

At model scale the fused gradients were closer to the reference at every tested shape with dropout on or off. Neither bfloat16 path matched the fp32 reference, whose attention core also used bfloat16. [Gradient comparison](artifacts/gradient-parity-model-scale.md)

## Reproduction

The interleaved rehearsal ran twice per checkout from an empty Hub cache and scratch root in 660 seconds. [Cold-run measurements](artifacts/muse-glimmer-h200-cold.json)

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for this [manifest](submission.yaml) command.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

## Platforms used

- Modal staged the model and data on CPU, then ran the [reference command](../scripts/benchmarks/reference/compare.py) on one H200 from the mounted checkout. The [full sweep](artifacts/muse-glimmer-h200-sweep.json) took 14,610.2 seconds. The [four cold launches](artifacts/muse-glimmer-h200-cold.json) were a separate job.
- Lovable generated the results site from two build prompts (the site, then the explorer) and hosts it. Its interactive explorer shows this entry's 9 measured points, plus 1 that did not fit, each linked to its source file. [Results page](https://white-halo-results-atlas.lovable.app/opt-meta).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
