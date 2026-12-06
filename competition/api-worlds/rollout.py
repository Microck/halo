"""Greedy batched rollouts of the pinned base and its adapters against live episode services."""

import contextlib
import json
import re
import sys

from handbooks import EMPTY_THOUGHT, final_answer, prompt, render, seed_items, trace
from native import declarations
from pilot import generated_ids
from smoke import MODEL, REVISION
from worlds import Server, verify

TURNS = 16
# The longest reference note with its first action is 274 tokens. A later turn is one call or the final answer.
FIRST_TOKENS = 384
LATER_TOKENS = 192
# With thinking on, each turn gets this many more tokens for the thought that precedes its answer.
THOUGHT_TOKENS = 1024
# The post hoc arm: the first limit cut most thoughts off, so this one lets a thought run four times as long.
LONG_THOUGHT_TOKENS = 4096
THOUGHTS = {"thinking": THOUGHT_TOKENS, "thinking-long": LONG_THOUGHT_TOKENS}
# Arms that run the untouched weights: the note prompt, no note, and the note prompt with thinking on.
UNTUNED = ("base", "plain", *THOUGHTS)
BATCH = 48
# A later turn reads its conversation again, the thought included. Eager attention on a prefix of about
# 6,300 tokens takes about 8 bytes per head and token pair, which fits one H200 for 12 worlds and not for 48.
LONG_BATCH = 12
STOPS = ("<tool_call|>", "<turn|>", "<eos>", "<|tool_response>")


def load(adapters):
    """Pinned base on one GPU with every named adapter attached, so arms switch without a reload."""
    import torch
    from peft import PeftModel
    from transformers import Gemma4ForConditionalGeneration

    model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REVISION,
        token=False,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    )
    for i, (name, path) in enumerate(adapters.items()):
        if i == 0:
            model = PeftModel.from_pretrained(model, path, adapter_name=name)
        else:
            model.load_adapter(path, adapter_name=name)
    return model.eval()


@contextlib.contextmanager
def arm(model, name):
    """Select an adapter by name. The untuned arms run the untouched weights."""
    if name in UNTUNED:
        with model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext():
            yield
    else:
        model.set_adapter(name)
        model.eval()
        yield


class Scripted:
    """Stands in for the model in a CPU proof: it answers each conversation with the next reply of a script.

    `replies` maps a world's user message to the texts a model would generate for it, turn by turn.
    The limit of every turn is recorded, so a proof can check the token budget the loop asked for.
    """

    device = "cpu"

    def __init__(self, tokenizer, replies):
        self.tokenizer = tokenizer
        self.replies = {user: list(texts) for user, texts in replies.items()}
        self.limits = []

    def generate(self, input_ids, attention_mask, max_new_tokens, pad_token_id, **_):
        import torch

        self.limits.append(max_new_tokens)
        rows = []
        for ids, mask in zip(input_ids.tolist(), attention_mask.tolist(), strict=True):
            prefix = self.tokenizer.decode([t for t, m in zip(ids, mask, strict=True) if m], skip_special_tokens=False)
            (user,) = [u for u in self.replies if u in prefix]
            reply = self.tokenizer.encode(self.replies[user].pop(0), add_special_tokens=False)
            assert len(reply) <= max_new_tokens
            rows.append(ids + reply)
        width = max(map(len, rows))
        return torch.tensor([row + [pad_token_id] * (width - len(row)) for row in rows])


def reference_replies(tokenizer, world, thought=""):
    """The texts a model generates, turn by turn, when it follows the reference conversation.

    The first reply is the note with the first call, or the note with the refusal. Each later reply
    is one call or the final answer. A given thought precedes every reply.
    """
    reference = trace(world)
    messages, tools = reference["messages"], reference["tools"]
    head = render(tokenizer, messages[:2], tools).removesuffix(EMPTY_THOUGHT)
    full = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, enable_thinking=False)
    assert full.startswith(head) and full.endswith("<turn|>\n")
    replies = [r for r in re.split(r"<\|tool_response>.*?<tool_response\|>", full[len(head) : -1], flags=re.S) if r]
    if thought:
        # With thinking on, the model opens its first thought. After a service response the template
        # has already opened one, so a later reply starts inside it.
        replies = [("" if i else "<|channel>thought\n") + thought + "<channel|>" + r for i, r in enumerate(replies)]
    return replies


def play_scripted(tokenizer, items, thought=0):
    """Play reference conversations through the rollout loop on CPU and check every turn's limit.

    No model reads anything. The loop, the template, the parser, the service and the grader are the
    ones a GPU job uses, so a fault in any turn shows here first.
    """
    script = Scripted(
        tokenizer,
        {prompt(w)[1]["content"]: reference_replies(tokenizer, w, "A thought." if thought else "") for _, w in items},
    )
    rows = play(script, tokenizer, items, "note", thought)
    assert all(row["strict"] and row["calls"] == row["minimum"] for row in rows)
    assert script.limits[0] == FIRST_TOKENS + thought
    assert set(script.limits[1:]) <= {LATER_TOKENS + thought}
    return rows


def generate(model, tokenizer, prefixes, limit, stops):
    import torch

    inputs = tokenizer(prefixes, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=limit,
            eos_token_id=stops,
            pad_token_id=tokenizer.pad_token_id,
        )
    return [generated_ids(row, stops) for row in output[:, inputs.input_ids.shape[1] :].tolist()]


def play(model, tokenizer, items, style, thought=0):
    """Run each world to its final answer and grade the service state it leaves.

    `thought` is the number of extra tokens each turn gets for thinking. Zero turns thinking off.
    """
    worlds = [w for _, w in items]
    schemas = [declarations(w) for w in worlds]
    histories = [prompt(w, style) for w in worlds]
    servers = [Server(w) for w in worlds]
    finals = [None] * len(items)
    raw = [[] for _ in items]
    token_ids = [[] for _ in items]
    active = list(range(len(items)))
    stops = [tokenizer.convert_tokens_to_ids(t) for t in STOPS]
    for turn in range(TURNS):
        if not active:
            break
        prefixes = [render(tokenizer, histories[i], schemas[i], bool(thought)) for i in active]
        limit = (LATER_TOKENS if turn else FIRST_TOKENS) + thought
        outputs = generate(model, tokenizer, prefixes, limit, stops)
        continuing = []
        for i, prefix, ids in zip(active, prefixes, outputs, strict=True):
            text = tokenizer.decode(ids, skip_special_tokens=False)
            token_ids[i].append(ids)
            raw[i].append(text)
            try:
                parsed = tokenizer.parse_response(text, prefix=prefix, tools=schemas[i])
            except (ValueError, TypeError, KeyError):
                histories[i].append({"role": "assistant", "content": text})
                continue
            calls = parsed.get("tool_calls") or []
            content = parsed.get("content") or ""
            # A thought stays on the turn's first message, where the template renders it until the next request.
            # It has its own name: `thought` is the token count and sets the limit of every later turn.
            reasoning = {"reasoning": parsed["thinking"]} if parsed.get("thinking") else {}
            if not calls:
                finals[i] = final_answer(content)
                histories[i].append({"role": "assistant", "content": content, **reasoning})
                continue
            # Text before a call is its own message. The template then renders it first, as generated.
            if content:
                histories[i].append({"role": "assistant", "content": content, **reasoning})
                reasoning = {}
            histories[i].append({"role": "assistant", "tool_calls": calls, **reasoning})
            for call in calls:
                fn = call["function"]
                reply = servers[i].call(fn["name"], fn.get("arguments"))
                histories[i].append({"role": "tool", "name": fn["name"], "content": json.dumps(reply)})
            continuing.append(i)
        active = continuing
    return [
        {
            "index": items[i][0],
            **verify(server, finals[i]),
            "final": finals[i],
            "messages": histories[i],
            "raw": raw[i],
            "generated_token_ids": token_ids[i],
        }
        for i, server in enumerate(servers)
    ]


def play_safely(model, tokenizer, items, style, thought=0):
    """Halve a batch that does not fit. Long episodes can outlive their batch peers."""
    import torch

    try:
        return play(model, tokenizer, items, style, thought)
    except torch.OutOfMemoryError:
        if len(items) == 1:
            raise
    # The log must show a changed batch layout, since greedy outputs can depend on it.
    sys.stdout.write(f"A batch of {len(items)} worlds did not fit and is replayed in two halves\n")
    sys.stdout.flush()
    torch.cuda.empty_cache()
    mid = len(items) // 2
    return play_safely(model, tokenizer, items[:mid], style, thought) + play_safely(
        model, tokenizer, items[mid:], style, thought
    )


def write_records(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    tmp.replace(path)


def score_seed(model, tokenizer, name, split, seed, out, expired=lambda: False):
    """Play one seed of a split with one arm, a file per batch. Existing files are kept, so a rerun resumes."""
    items = seed_items(split, seed)
    passed = 0
    size = LONG_BATCH if name == "thinking-long" else BATCH
    for offset in range(0, len(items), size):
        path = out / name / f"{split}-{seed}-{offset:03d}.jsonl"
        if path.exists():
            passed += sum(json.loads(line)["strict"] for line in path.read_bytes().splitlines())
            continue
        if expired():
            return None
        with arm(model, name):
            rows = play_safely(
                model,
                tokenizer,
                items[offset : offset + size],
                "plain" if name == "plain" else "note",
                THOUGHTS.get(name, 0),
            )
        write_records(path, rows)
        passed += sum(row["strict"] for row in rows)
    report = {"arm": name, "split": split, "seed": seed, "strict": passed, "worlds": len(items)}
    sys.stdout.write(json.dumps(report) + "\n")
    sys.stdout.flush()
    return passed
