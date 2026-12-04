# Model-scale gradient check

`gradient-parity-model-scale.json` compares the step-1 LoRA gradients of the `muse-glimmer-30b-sft-lora-1gpu` row on its first batch, at 8192x1, 16384x1 and 8192x2, against an fp32 reference. It was made by `gradient-parity-model-scale.py`.

- Hardware: one NVIDIA H200.
- Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Commit: `d8326f163c5f826a6946bfe065f5b3dad7f18a87`, cloned clean; the data hashes match the sweep's.
- Platform: one Hugging Face Jobs `h200` job on 2026-12-04. It is not part of the Modal sweep.
- Command, once per shape, from the checkout root with `PYTHONPATH` set to it: `python competition/artifacts/gradient-parity-model-scale.py CONFIG OUT_JSON`. `CONFIG` is the row config as the kit renders it at that shape, with `REF_STEPS=6`.

The run takes six steps on the same first batch, from the same starting adapter and RNG state. The steps are fused bf16 (this branch), stock bf16 (the same checkout with the fused classes swapped back) and the fp32 reference, each with LoRA dropout 0.05 and with 0. The script captures the gradients before the optimizer and then drops them, and it turns clipping off.

The fp32 reference runs the stock code with fp32 activations, fp32 LoRA weights and every linear layer in fp32, with TF32 off. The attention core stays on the row's `flash_attention_3` kernel in bf16, which has no fp32 path.

Here `rel_l2` is ‖g − g_fp32‖ / ‖g_fp32‖, over all LoRA gradients. All three variants gave the same step-1 loss to within 2e-4.

| Shape | Dropout | fp32 norm | Fused norm | Fused rel_l2 | Fused cosine | Stock norm | Stock rel_l2 | Stock cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192x1 | 0.05 | 1.002 | 1.083 | 0.400 | 0.929 | 1.740 | 1.506 | 0.504 |
| 8192x1 | 0 | 0.991 | 1.071 | 0.341 | 0.949 | 1.725 | 1.497 | 0.513 |
| 16384x1 | 0.05 | 1.091 | 1.066 | 0.534 | 0.854 | 4.303 | 3.868 | 0.203 |
| 16384x1 | 0 | 1.080 | 1.058 | 0.504 | 0.871 | 4.161 | 3.769 | 0.212 |
| 8192x2 | 0.05 | 1.239 | 0.957 | 0.702 | 0.714 | 1.206 | 0.862 | 0.618 |
| 8192x2 | 0 | 1.214 | 0.951 | 0.682 | 0.733 | 1.190 | 0.845 | 0.636 |

At every shape and both dropout settings, the fused gradients are closer to the fp32 reference than the stock ones, by relative L2 and by cosine. Turning dropout off changes neither side's distance much. At 8192x2 the fused gradient norm is lower than the fp32 norm, and the stock norm is closer to it, but the stock direction is further off.

Most of the stock excess lies in layers 5 to 9. There, the stock relative L2 is 3.6 to 6.2 at 8192x1 and 7.2 to 11.9 at 16384x1, and the fused one is 0.9 to 1.05. Per layer, the fused path is closer in 33, 49 and 27 of the 52 layers at the three shapes. Where stock is closer, the margin is at most 0.1. Neither bf16 path matches fp32: both differ by a relative L2 of 0.34 or more, as the model page's Known limits describes for bf16 gradients on this model.
