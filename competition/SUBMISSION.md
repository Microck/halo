# Reading dated policy rules on unseen API handbooks

Track `ft-gemma`, `google/gemma-4-26B-A4B-it`. Public-fork branch [`ft/gemma-policy-v2-release`](https://github.com/Microck/halo/tree/ft/gemma-policy-v2-release). Team lead: @Microck.

Halo trained an attention LoRA adapter to write a short policy-resolution note before its first API action. The swap result covers two rules on synthetic handbooks. It does not establish transfer to a real service or an advantage over a base model with thinking on. The run reused Gemma, SQuAD 2.0, GSM8K, MMLU Global Facts and IFEval.

In the preregistered instruction-swap test, changing only the rule sentence changed which clause governed the request. The base passed both readings of 8/72 handbook pairs; the adapter passed 67/72. Each of four scripts that ignored the sentence passed 0/72. An otherwise perfect reader choosing an ordering at random for each reading would pass about 18/72 pairs in expectation.

On 252 hard worlds (each a synthetic handbook, API state and dated request) under rules held out from adapter training, the base passed 65/252 and the adapter passed 235/252. A script that never read the rule sentence passed 250/252. The held-out score alone does not establish that the adapter followed the sentence.

[Swap scores](artifacts/swap-scores.json) · [Held-out scores](artifacts/heldout-scores.json)

[Thinking controls](artifacts/evaluation-details.md) cover a different question. The primary comparison uses thinking off. The preregistered 1,024-token thinking arm passed 15/252 and hit the first-turn limit on 237. The post hoc 4,096-token arm covered 24 permitted requests, with 22 base and 23 adapter passes. Only one seed ran in that follow-up. Batches of 12 ran out of memory, so the evaluator used six. Greedy outputs can change with batch size.

## Reproduction

The [training recipe](api-worlds/resolve-sft.yaml) used seed 13. The [H200 job](artifacts/resolve-training.json) took 21.25 minutes, including 555 seconds of training. Run `finetune.command` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` from this checkout. For the [held-out protocol](artifacts/heldout-protocol.json), `finetune.eval_command` scores both arms once with greedy decoding on three panels generated with seeds 9801, 9802 and 9803. The [original protocol](artifacts/resolve-protocol.json) covers the trained rules.

### Optional short check

The short run scores the base and the adapter on the same eight development worlds with the pinned Hub evaluator. With empty caches it took [91.27 seconds on base](artifacts/resolve-portable-base.json) and [89.04 seconds on the submission](artifacts/resolve-portable-head.json).

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for this [manifest](submission.yaml) command.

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
