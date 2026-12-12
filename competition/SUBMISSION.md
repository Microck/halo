# Inkling-2-Mini LoRA step time

Track `opt-inkling`, `thinkingmachines/Inkling-2-Mini`. Public-fork branch [`opt/inkling-fused-softcap-glu`](https://github.com/Microck/halo/tree/opt/inkling-fused-softcap-glu). Team lead: @Microck.

Throughput rose from **2,440.0 to 3,586.5 tokens/s/GPU** on one H200, a 1.47x gain. Each figure is the geometric mean over the nine distinct shapes that fit. The reference row ran 25 steps with seed 42, discarded one warm-up per side and interleaved three repeats. Every repeat passed the data and loss checks. Peak memory fell at every measured shape. [Rates, memory and checks by shape](artifacts/report.txt)

Four Triton kernels fused softcapped SwiGLU, the block and message attention residuals, and the Mini message gate. This avoided materializing the normalized block stack. Padded batches shared one FlexAttention call across rows. The implementation reused no third-party work beyond the track baseline.

## Scope

Of the row’s 12 points, neither checkout fit 32k tokens even at batch one. At 16k the largest fitting batch was one, so both labels referred to the same launch. Batched FlexAttention required batch two or greater. On CUDA the GLU switch disabled only GLU. The fused residual kernels had no off switch.

An earlier B200 check with routing and gate weights pinned matched the base bit for bit when the kernels used eager operations. Against an fp64 reference, first-step LoRA gradient relative L2 error was 1.488 for eager and 0.399 for fused. The gradient comparison ran only on B200. The H200 result used the reference row’s loss checks. The [H200 sweep](artifacts/result.json) and the [B200 development profile](artifacts/dev-b200/trace-summary-base-8192x1.json) are separate runs. [Gradient comparison](artifacts/dev-b200/gradient-parity-1024x1.json)

CPU coverage for the change came from [residual kernel tests](../tests/cpu/kernels/test_inkling2_residual.py), [softcapped GLU tests](../tests/cpu/models/test_inkling2_softcapped_glu.py) and [relative FlexAttention tests](../tests/cpu/models/test_inkling2_relative_flex.py).

## Reproduction

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for this [manifest](submission.yaml) command. Run it once from each checkout on one H200.

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

The base launch from an empty Hub cache and scratch root took 189.6 seconds with download, data build and compilation. Subsequent head and base launches took 97.9 and 89.1 seconds. The job's time limit left no room for the second head launch. A fourth launch at the slowest observed time would bring the total to 566.2 seconds, an estimate. [Cold-run record](artifacts/cold-rehearsal.json)

## Platforms used

- Lovable generated the results site from two build prompts (the site, then the explorer) and hosts it. Its interactive explorer shows this entry's 9 measured points, plus 1 that did not fit, each linked to its source file. [Results page](https://white-halo-results-atlas.lovable.app/opt-inkling).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
