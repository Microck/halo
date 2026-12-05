"""Turn items and model samples into the training files of the two stages.

Stage 1 (SFT) teaches the response format and the scheduling work. Its confidence field is drawn uniformly from
``CONFIDENCE_GRID``: Stage 1 has no evidence yet of how often the tuned model is right, so it teaches the field
and leaves every grid value in support. Question rows repeat the base model's own answer, so Stage 1 teaches the
format and adds no facts the model would then state with borrowed certainty. ``--renditions`` swaps the generated
text of an order for its accepted hosted-model rewrite (``frontier rephrase``); the label stays the generator's.

Stage 2 (offline GRPO) takes K sampled responses of the Stage 1 model per prompt, gives each one grid value by a
random permutation (every group covers the whole grid), and scores it with the Brier reward. With one reward per
grid value the policy-gradient sum over a group is the policy's expected reward, with no importance weights.

    python -m scripts.calibrated_cascade.build_data sft --orders sft_orders.jsonl --qa qa_pool.jsonl \\
        --qa-answers base_qa_answers.jsonl --renditions renditions_nebius.jsonl --out train_sft.jsonl
    python -m scripts.calibrated_cascade.build_data grpo --items cal_items.jsonl --samples cal_samples.jsonl \\
        --out train_grpo.jsonl --ablation-out train_ablation_sft.jsonl
"""

from __future__ import annotations

import argparse
import collections
import random

from scripts.calibrated_cascade import qa_pool, verifier
from scripts.calibrated_cascade.common import (
    CONFIDENCE_GRID,
    brier_reward,
    dump_answer,
    messages,
    parse_response,
    read_jsonl,
    set_confidence,
    write_jsonl,
)


def grade(item: dict, response: str) -> dict:
    """Score a response to any item of the task."""
    if item["kind"] == "workorder":
        return verifier.grade(item["spec"], response)
    return qa_pool.grade(item, response)


def sft_rows(orders: list[dict], questions: list[dict], base_answers: dict[str, str], seed: int) -> list[dict]:
    """Stage 1 rows: gold scheduling responses, and the base model's own short answers to the questions.

    ``base_answers`` maps a question id to the base model's response. A question whose response did not parse is
    left out: there is no answer of the model's own to repeat.
    """
    rng = random.Random(f"sft-confidence-{seed}")
    rows = []
    for item in orders:
        answer = {**item["gold"], "confidence": rng.choice(CONFIDENCE_GRID)}
        rows.append({"messages": [
            *messages(item["text"]), {"role": "assistant", "content": f"{item['trace']}\n{dump_answer(answer)}"}]})  # fmt: skip
    for item in questions:
        parsed = parse_response(base_answers.get(item["id"], ""))
        if not parsed or not isinstance(parsed.get("answer"), (str, int, float)) or isinstance(parsed["answer"], bool):
            continue
        answer = {"answer": str(parsed["answer"]), "confidence": rng.choice(CONFIDENCE_GRID)}
        rows.append({"messages": [
            *messages(item["text"]), {"role": "assistant", "content": dump_answer(answer)}]})  # fmt: skip
    rng.shuffle(rows)
    return rows


def grpo_rows(items: list[dict], samples: dict[str, list[str]], seed: int) -> tuple[list[dict], list[dict], dict]:
    """Stage 2 groups, the matched SFT ablation rows, and a summary.

    Each group holds the sampled responses of one prompt that end in a JSON object with a confidence, each with a
    grid value assigned by a seeded permutation and its Brier reward. A group needs at least two such responses.

    The ablation rows use the same samples under plain SFT: the most frequent sampled response, with the grid
    value nearest the share of the prompt's samples that are right.
    """
    rng = random.Random(f"grpo-confidence-{seed}")
    groups, ablation = [], []
    stats = collections.Counter()
    for item in items:
        usable = [text for text in samples.get(item["id"], []) if set_confidence(text, 0.5) is not None]
        usable = usable[: len(CONFIDENCE_GRID)]
        if len(usable) < 2:
            stats["dropped_prompts"] += 1
            continue
        verdicts = [grade(item, text)["correct"] for text in usable]
        grid = rng.sample(CONFIDENCE_GRID, len(usable))
        completions = [set_confidence(text, value) for text, value in zip(usable, grid, strict=True)]
        rewards = [brier_reward(value, right) for value, right in zip(grid, verdicts, strict=True)]
        groups.append({
            "prompt": messages(item["text"]),
            "completions": [[{"role": "assistant", "content": text}] for text in completions],
            "rewards": rewards,
        })  # fmt: skip
        share = sum(verdicts) / len(verdicts)
        nearest = min(CONFIDENCE_GRID, key=lambda value: abs(value - share))
        common = collections.Counter(usable).most_common(1)[0][0]
        ablation.append({"messages": [
            *messages(item["text"]), {"role": "assistant", "content": set_confidence(common, nearest)}]})  # fmt: skip
        stats["groups"] += 1
        stats["rows"] += len(usable)
        stats["right_rows"] += sum(verdicts)
        stats["all_right" if all(verdicts) else "all_wrong" if not any(verdicts) else "mixed"] += 1
    return groups, ablation, dict(stats)


def confidence_rows(items: list[dict], samples: dict[str, list[str]], seed: int) -> tuple[list[dict], dict]:
    """Stage 2 groups that train the confidence field only: one fixed Stage 1 response, once per grid value.

    Every completion of a group shares the response's step lines and answer and differs only in its confidence, so
    the identical tokens receive advantages that sum to zero under ``z_norm`` and their gradients cancel: the loss
    moves the confidence and leaves the answer to Stage 1. (``grpo_rows`` instead puts different responses in a
    group with randomly assigned confidences, which hands each response's step lines a random-sign advantage.)

    The reward is the Brier term ``1 - (p - c)^2``, a proper scoring rule per response; the ``0.5 c`` bonus of
    ``brier_reward`` is constant within such a group, so ``z_norm`` would remove it anyway. Each prompt gives one
    seeded random response; a prompt whose samples are both right and wrong also gives one of the other verdict,
    so the policy sees a right and a wrong response to the same prompt.
    """
    rng = random.Random(f"grpo-confidence-only-{seed}")
    groups = []
    stats = collections.Counter()
    for item in items:
        usable = [text for text in samples.get(item["id"], []) if set_confidence(text, 0.5) is not None]
        if not usable:
            stats["dropped_prompts"] += 1
            continue
        verdicts = {text: grade(item, text)["correct"] for text in usable}
        first = rng.choice(usable)
        chosen = [first]
        others = [text for text in usable if verdicts[text] != verdicts[first]]
        if others:
            chosen.append(rng.choice(others))
        for text in chosen:
            right = verdicts[text]
            groups.append({
                "prompt": messages(item["text"]),
                "completions": [[{"role": "assistant", "content": set_confidence(text, value)}]
                                for value in CONFIDENCE_GRID],
                "rewards": [1.0 - (value - float(right)) ** 2 for value in CONFIDENCE_GRID],
            })  # fmt: skip
            stats["right_groups" if right else "wrong_groups"] += 1
        stats["prompts"] += 1
        stats["paired_prompts"] += len(chosen) == 2
    stats["groups"] = len(groups)
    return groups, dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    sft = sub.add_parser("sft")
    sft.add_argument("--orders", required=True)
    sft.add_argument("--qa", required=True, help="the question pool; its sft split is used")
    sft.add_argument("--qa-answers", required=True, help="base-model responses, rows of {id, response}")
    sft.add_argument("--renditions", default="", help="accepted rewrites; each replaces the text of its order")
    sft.add_argument("--seed", type=int, default=1)
    sft.add_argument("--out", required=True)
    grpo = sub.add_parser("grpo")
    grpo.add_argument("--items", required=True)
    grpo.add_argument("--samples", required=True, help="Stage 1 samples, rows of {id, response}, K per id")
    grpo.add_argument("--seed", type=int, default=1)
    grpo.add_argument("--out", required=True)
    grpo.add_argument("--ablation-out", required=True)
    grpo.add_argument("--confidence-only", action="store_true",
                      help="write confidence_rows groups instead (no ablation file); --ablation-out is ignored")
    args = parser.parse_args()

    if args.mode == "sft":
        answers = {row["id"]: row["response"] for row in read_jsonl(args.qa_answers)}
        questions = [item for item in read_jsonl(args.qa) if item["split"] == "sft"]
        rewritten = {row["source_id"]: row for row in read_jsonl(args.renditions)} if args.renditions else {}
        orders = [rewritten.get(item["id"], item) for item in read_jsonl(args.orders)]
        rows = sft_rows(orders, questions, answers, args.seed)
        write_jsonl(args.out, rows)
        print(f"{len(rows)} SFT rows")  # noqa: T201
        return
    samples: dict[str, list[str]] = collections.defaultdict(list)
    for row in read_jsonl(args.samples):
        samples[row["id"]].append(row["response"])
    if args.confidence_only:
        groups, stats = confidence_rows(read_jsonl(args.items), samples, args.seed)
        write_jsonl(args.out, groups)
        print(stats)  # noqa: T201
        return
    groups, ablation, stats = grpo_rows(read_jsonl(args.items), samples, args.seed)
    write_jsonl(args.out, groups)
    write_jsonl(args.ablation_out, ablation)
    print(stats)  # noqa: T201


if __name__ == "__main__":
    main()
