# Reading dated policy rules on unseen API handbooks

Track `ft-gemma`, `google/gemma-4-26B-A4B-it`. Public-fork branch `ft/gemma-policy-v2-release`. Team lead @Microck.

In the preregistered instruction-swap test, changing only the rule sentence changed which clause governed the request. The base passed both readings of 8/72 handbooks; the adapter passed 67/72. Each of four scripts that ignored the sentence passed 0/72. An otherwise perfect reader choosing an ordering at random for each reading would pass about 18/72 pairs in expectation.

On 252 hard worlds under rules held out from adapter training, the base passed 65/252 and the adapter passed 235/252. A script that never read the rule sentence passed 250/252. The held-out score alone does not establish that the adapter followed the sentence.

[Swap scores](artifacts/swap-scores.json) · [Held-out scores](artifacts/heldout-scores.json)

Halo trained an attention LoRA adapter to write a short policy-resolution note before its first API action. The base and adapter read the same prompt with thinking off. The swap result covers two rules on synthetic handbooks. It does not establish transfer to a real service or an advantage over a base model with thinking on. The run reused Gemma, SQuAD 2.0, GSM8K, MMLU Global Facts and IFEval.

## Reproduce the paired check

The short run scores the base and the adapter on the same eight development worlds.

```bash
d=$(mktemp -d /tmp/gemma-replay.XXXXXXXX) && hf download Microck/dated-api-policy-worlds-v2 --repo-type dataset --revision 9528d0458dec1b125470ee48dbf8d29d3727b522 --include 'replay/*' --local-dir "$d" && hf download Microck/gemma-dated-api-policy-v2 adapter_config.json adapter_model.safetensors --revision a37fd986f4996e79d588db52c490959693b478c1 --local-dir "$d/adapter" && python -EB "$d/replay/competition/api-worlds/resolve-eval.py" "$d/scores" "$d/adapter" --short
```

[Full evaluation and rerun instructions](artifacts/evaluation-details.md)

## Platforms used

- Hugging Face Jobs ran the pilot, the training run, every evaluation and the short replays, each on one H200 in the Halo image.
- Lovable generated the results site and its interactive explorer from two build prompts and hosts it. This entry's results page and its 10 explorer points, each linked to its source file, were added as site content through the site's GitHub sync. [Results page](https://white-halo-results-atlas.lovable.app/ft-gemma).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
