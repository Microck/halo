"""Disjoint general controls for extractive QA, abstention and single-turn tool use."""

import hashlib
import json
import random
import re
import string
from pathlib import Path

from pilot import generated_ids

# Each file holds unmodified excerpts of SQuAD 2.0 dev, Rajpurkar, Jia and Liang (2018), CC BY-SA 4.0.
# No question is in two files. In the first two the order within a stratum is the pilot shuffle, 32 per seed.
FROZEN = {
    "squad-controls.jsonl": "49d63a13cf40f526e9e9b22aba909b7bfcefd881ec9a2a0b239d07c0fca23291",
    "corrected-controls.jsonl": "8c008c516d6b8de376d59d00208875728e5bd7576bc8e38d520049238b5d81a6",
    "goal-controls.jsonl": "ee9c9331dafc29f1b85f6f7a052737c3fbbd1fbdfc1b98f0c129702ac8e95903",
}
# The held-out evaluation scores 150 items of each kind. Its tool requests come from this seed alone.
GOAL_COUNT = 150
GOAL_TOOL_SEED = 86011
SQUAD = (
    "rajpurkar/squad_v2",
    "3ffb306f725f7d2ce8394bc1873b24868140c412",
    "squad_v2/validation-00000-of-00001.parquet",
)


def qa_populations(*, corrected=False, filename=None):
    filename = filename or ("corrected-controls.jsonl" if corrected else "squad-controls.jsonl")
    raw = Path(__file__).with_name(filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN[filename]:
        raise ValueError("Frozen control items changed")
    groups = {"reading": [], "unanswerable": []}
    for line in raw.splitlines():
        row = json.loads(line)
        groups[row["kind"]].append((row["id"], row["context"], row["question"], row["answers"]))
    return groups


def normalize(text):
    return " ".join(
        re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(str.maketrans("", "", string.punctuation))).split()
    )


# Three everyday functions share one schema catalogue. Each request selects exactly one.
FUNCTIONS = {
    "forecast": ("Look up the weather forecast", "city", "day"),
    "translate": ("Translate a text into a target language", "text", "language"),
    "remind": ("Create a reminder on a date", "task", "date"),
}


def tool_item(seed, i):
    rng = random.Random(seed * 1000 + i)
    day = f"2027-{rng.randint(1, 12):02}-{rng.randint(1, 28):02}"
    city = rng.choice(["Lima", "Prague", "Osaka", "Seattle", "Tunis", "Quito", "Accra"])
    lang = rng.choice(["Italian", "Japanese", "French", "Arabic", "German"])
    phrase = f"Order {seed * 100 + i} is ready"
    task = f"Collect parcel {seed * 100 + i}"
    name, args, request = [
        ("forecast", {"city": city, "day": day}, f"Get the weather forecast for {city} on {day}."),
        ("translate", {"text": phrase, "language": lang}, f'Translate "{phrase}" into {lang}.'),
        ("remind", {"task": task, "date": day}, f'On {day}, remind me to do this task: "{task}".'),
    ][i % 3]
    tools = []
    for func, (desc, k, v) in FUNCTIONS.items():
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": func,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {k: {"type": "string"}, v: {"type": "string"}},
                        "required": [k, v],
                    },
                },
            }
        )
    return request, tools, {"name": name, "arguments": args}


def graded(kind, parsed, label):
    """Whether a parsed reply is the one expected call, or a normalized match of an accepted answer."""
    if kind == "tool":
        return [c.get("function") for c in parsed.get("tool_calls", [])] == [label]
    return normalize(parsed.get("content") or "") in {normalize(v) for v in (label or ["UNANSWERABLE"])}


def run_controls(model, tok, groups, seed, count, *, qa_block=None):
    import torch

    stops = [tok.convert_tokens_to_ids(s) for s in ("<eos>", "<turn|>", "<tool_call|>")]
    records = []
    for kind in ("reading", "unanswerable", "tool"):
        for start in range(0, count, 8):
            prompts = []
            metadata = []
            for i in range(start, min(start + 8, count)):
                if kind == "tool":
                    request, tools, label = tool_item(seed, i)
                    messages = [{"role": "user", "content": request}]
                    item_id = f"ordinary-tool-{seed}-{i}"
                else:
                    item_id, context, question, label = groups[kind][
                        (seed - 1 if qa_block is None else qa_block) * 32 + i
                    ]
                    tools = None
                    messages = [
                        {
                            "role": "user",
                            "content": "Answer using only a short span from the passage. "
                            "If the answer is absent, reply UNANSWERABLE.\n\n" + context + "\n\n" + question,
                        }
                    ]
                prompts.append(
                    tok.apply_chat_template(
                        messages, tools=tools, tokenize=False, enable_thinking=False, add_generation_prompt=True
                    )
                )
                metadata.append((item_id, tools, label, messages))
            inputs = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=96,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=stops,
                )
            for (item_id, tools, label, messages), prefix, seq in zip(
                metadata, prompts, outputs[:, inputs.input_ids.shape[1] :].tolist(), strict=True
            ):
                ids = generated_ids(seq, stops)
                raw = tok.decode(ids, skip_special_tokens=False)
                try:
                    parsed = tok.parse_response(raw, prefix=prefix, tools=tools)
                except (ValueError, TypeError, KeyError):
                    parsed = {}
                records.append(
                    {
                        "id": item_id,
                        "kind": kind,
                        "correct": graded(kind, parsed, label),
                        "response": raw,
                        "generated_token_ids": ids,
                        "parsed": parsed,
                        "messages": messages,
                        "tools": tools,
                        "expected": label,
                    }
                )
    return records


def goal_rows(parquet):
    """The rows of goal-controls.jsonl from the pinned SQuAD 2.0 validation file. Needs pyarrow.

    Questions already in an earlier control file are left out. The rest are ordered by the SHA-256
    of their ID under a fixed prefix, and the first 150 with an answer and the first 150 without
    one are kept. No model output enters the choice.
    """
    import pyarrow.parquet as pq

    here = Path(__file__).parent
    used = {
        json.loads(line)["id"]
        for name in ("squad-controls.jsonl", "corrected-controls.jsonl")
        for line in (here / name).read_bytes().splitlines()
    }
    rows = [r for r in pq.read_table(parquet).to_pylist() if r["id"] not in used]
    rows.sort(key=lambda r: hashlib.sha256(("goal-controls/" + r["id"]).encode()).hexdigest())
    kept = {"reading": [], "unanswerable": []}
    for r in rows:
        answers = list(dict.fromkeys(r["answers"]["text"]))
        group = kept["reading" if answers else "unanswerable"]
        if len(group) < GOAL_COUNT:
            group.append(
                {
                    "kind": "reading" if answers else "unanswerable",
                    "id": r["id"],
                    "context": r["context"],
                    "question": r["question"],
                    "answers": answers,
                    "source": f"{SQUAD[0]}@{SQUAD[1]}",
                    "license": "CC BY-SA 4.0",
                }
            )
    return kept["reading"] + kept["unanswerable"]


if __name__ == "__main__":
    import sys

    sys.stdout.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in goal_rows(sys.argv[1])))
