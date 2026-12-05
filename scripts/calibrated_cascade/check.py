"""The check turn: a second pass that reads the probability that a Stage 1 answer is exactly right.

Pass 1 is Stage 1 answering a request, unchanged. Pass 2 appends one user turn, ``CHECK_QUESTION``, to the
conversation ``[system, request, Pass 1 answer]`` and reads the next-token logits. The confidence is

    P(yes) / (P(yes) + P(no)),  P(yes) = p("yes") + p("Yes"),  P(no) = p("no") + p("No")

from one forward pass, so it is continuous and nothing is sampled. This is the P(True) readout of Kadavath et al.
(2022). The check adapter is a LoRA over the merged Stage 1 weights trained with Halo SFT on rows whose last
assistant turn is "yes" or "no", the verifier's verdict on that exact Stage 1 answer
(``train_on_last_assistant_only``): cross-entropy on one token is log loss on correctness. Pass 1 never loads the
check adapter, so the answers stay Stage 1's.

The same readout without the adapter is the untrained reader (base weights, or Stage 1 weights reading their own
answers), the baseline the trained adapter must beat.

    python -m scripts.calibrated_cascade.check rows --items cal_items.jsonl check_orders.jsonl \\
        --samples stage1_rollouts.jsonl check_rollouts.jsonl --families qa shift check_a check_b \\
        --out train_check.jsonl
    python -m scripts.calibrated_cascade.check score --items eval_items.jsonl --responses graded-seed1.jsonl \\
        --adapters <stage 1 adapter> --check-adapter <check adapter> --out pyes.jsonl
"""

from __future__ import annotations

import argparse
import collections
import random

from scripts.calibrated_cascade import build_data
from scripts.calibrated_cascade.common import BASE_REVISION, SYSTEM_PROMPT, read_jsonl, write_jsonl

CHECK_QUESTION = "Is the answer above exactly right? Reply yes or no."
YES, NO = ("yes", "Yes"), ("no", "No")


def check_messages(item: dict, answer: str) -> list[dict]:
    """The Pass 2 conversation of one item and one Pass 1 answer, without the verdict."""
    return [{"role": "system", "content": item.get("system", SYSTEM_PROMPT)},
            {"role": "user", "content": item["text"]},
            {"role": "assistant", "content": answer},
            {"role": "user", "content": CHECK_QUESTION}]  # fmt: skip


def family(item: dict) -> str:
    """The calibration group of an item: ``qa`` for questions, the generator family for work orders."""
    return "qa" if item["kind"] == "qa" else item["spec"]["family"]


def rows(items: list[dict], samples: list[dict], families: set[str], seed: int) -> tuple[list[dict], dict]:
    """One SFT row per (item, sample) of the chosen families, labeled by the verifier, in shuffled order.

    Labels are not balanced: how often Stage 1 is right in each group is the signal the adapter must learn.
    Returns the rows and per-group counts and base rates."""
    by_id = {item["id"]: item for item in items}
    out, stats = [], collections.defaultdict(lambda: [0, 0])
    for sample in samples:
        item = by_id.get(sample["id"])
        if item is None or family(item) not in families:
            continue
        correct = bool(build_data.grade(item, sample["response"])["correct"])
        verdict = {"role": "assistant", "content": "yes" if correct else "no"}
        out.append({"messages": [*check_messages(item, sample["response"]), verdict]})
        key = f"{family(item)}/{item['lang']}"
        stats[key][0] += 1
        stats[key][1] += correct
    random.Random(f"check-rows-{seed}").shuffle(out)
    summary = {key: {"rows": n, "base_rate": round(right / n, 4)} for key, (n, right) in sorted(stats.items())}
    return out, summary


def verdict_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    """The single-token ids of the yes and no words; a word that is not one token is refused."""
    ids = {}
    for word in (*YES, *NO):
        encoded = tokenizer.encode(word, add_special_tokens=False)
        if len(encoded) != 1:
            raise SystemExit(f"{word!r} is {len(encoded)} tokens; the readout needs one")
        ids[word] = encoded[0]
    return [ids[w] for w in YES], [ids[w] for w in NO]


def render_check_ids(tokenizer, item: dict, answer: str) -> list[int]:
    encoded = tokenizer.apply_chat_template(check_messages(item, answer), add_generation_prompt=True, tokenize=True)
    return list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)


def p_yes(model, tokenizer, pairs: list[tuple[dict, str]], batch_size: int = 16) -> list[float]:
    """P(yes) / (P(yes) + P(no)) for each (item, answer) pair, from one forward pass each.

    Conversations are sorted by length and right-padded, so every row keeps its own positions and the logit read
    is at its last real token; the result does not depend on the batch."""
    import torch  # noqa: PLC0415 - heavy imports only where a GPU box runs this

    yes_ids, no_ids = verdict_token_ids(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    encoded = sorted(((render_check_ids(tokenizer, item, answer), index) for index, (item, answer) in
                      enumerate(pairs)), key=lambda pair: len(pair[0]))  # fmt: skip
    out = [0.0] * len(pairs)
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start : start + batch_size]
        width = max(len(ids) for ids, _ in batch)
        input_ids = torch.tensor([ids + [pad_id] * (width - len(ids)) for ids, _ in batch], device=model.device)
        attention = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch], device=model.device)
        with torch.inference_mode():
            logits = model(input_ids=input_ids, attention_mask=attention).logits
        last = torch.tensor([len(ids) - 1 for ids, _ in batch], device=model.device)
        probs = torch.softmax(logits[torch.arange(len(batch), device=model.device), last].float(), dim=-1)
        yes = probs[:, yes_ids].sum(-1)
        no = probs[:, no_ids].sum(-1)
        for (_, index), y, n in zip(batch, yes.tolist(), no.tolist(), strict=True):
            out[index] = y / (y + n) if y + n > 0 else 0.5
        del logits, probs
    return out


def load_reader(adapters: list[str], check_adapter: str | None, revision: str = BASE_REVISION):
    """The reader model: the base with ``adapters`` merged in order, plus the check adapter (not merged)."""
    from peft import PeftModel  # noqa: PLC0415

    from scripts.calibrated_cascade.run_eval import adapter_dir, merged_model  # noqa: PLC0415

    model = merged_model(adapters, revision)
    if check_adapter:
        model = PeftModel.from_pretrained(model, adapter_dir(check_adapter))
    return model.cuda().eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("rows", help="SFT rows of the check adapter from graded Stage 1 samples")
    build.add_argument("--items", nargs="+", required=True)
    build.add_argument("--samples", nargs="+", required=True, help="Stage 1 responses: rows of {id, response}")
    build.add_argument("--families", nargs="+", required=True, help="groups to keep: qa, shift, check_a, ...")
    build.add_argument("--limit", type=int, default=0, help="keep the first N rows after shuffling (pilot)")
    build.add_argument("--seed", type=int, default=1)
    build.add_argument("--out", required=True)
    score = sub.add_parser("score", help="P(yes) of stored Pass 1 answers under a reader")
    score.add_argument("--items", nargs="+", required=True)
    score.add_argument("--responses", nargs="+", required=True, help="rows of {id, seed, response}")
    score.add_argument("--adapters", nargs="*", default=[], help="merged into the reader's weights, in order")
    score.add_argument("--check-adapter", default="", help="the check adapter; empty = untrained reader")
    score.add_argument("--revision", default=BASE_REVISION)
    score.add_argument("--batch-size", type=int, default=16)
    score.add_argument("--out", required=True)
    args = parser.parse_args()

    items = [item for path in args.items for item in read_jsonl(path)]
    if args.command == "rows":
        samples = [row for path in args.samples for row in read_jsonl(path)]
        out, summary = rows(items, samples, set(args.families), args.seed)
        if args.limit:
            out = out[: args.limit]
        write_jsonl(args.out, out)
        print({"rows": len(out), "groups": summary})  # noqa: T201
        return

    from transformers import AutoTokenizer  # noqa: PLC0415

    from scripts.calibrated_cascade.common import BASE_MODEL  # noqa: PLC0415

    by_id = {item["id"]: item for item in items if item["kind"] != "control"}
    answers = [row for path in args.responses for row in read_jsonl(path) if row["id"] in by_id]
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=args.revision)
    model = load_reader(args.adapters, args.check_adapter or None, args.revision)
    probs = p_yes(model, tokenizer, [(by_id[row["id"]], row["response"]) for row in answers], args.batch_size)
    write_jsonl(args.out, [{"id": row["id"], "seed": row["seed"], "p_yes": p} for row, p in zip(answers, probs,
                                                                                               strict=True)])  # fmt: skip


if __name__ == "__main__":
    main()
