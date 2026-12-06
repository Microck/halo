"""Paired prompt-only pilot. Each completed batch is persisted before the next arm runs."""

import argparse
import json
import time
from pathlib import Path

from native import declarations, native_trace, prompt
from smoke import MODEL, REVISION, evaluate
from worlds import Server, generate, verify


def render(tokenizer, messages, tools):
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, enable_thinking=False, add_generation_prompt=True
    )


def generated_ids(tokens, stops):
    """Keep the generated stop token and discard only padding after it."""
    for i, token in enumerate(tokens):
        if token in stops:
            return tokens[: i + 1]
    return tokens


def decode_final(text):
    text = (text or "").strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    try:
        return json.loads(text)
    except ValueError:
        return None


def prove(tokenizer):
    import re

    checked = 0
    for seed in range(32):
        world = generate("dev", seed)
        trace = native_trace(world)
        h = trace["messages"]
        for i in range(2, len(h), 2):
            prefix = render(tokenizer, h[:i], trace["tools"])
            assert "<|tool>declaration:" in prefix
            full = tokenizer.apply_chat_template(
                h[: i + 1], tools=trace["tools"], tokenize=False, enable_thinking=False
            )
            if "tool_calls" in h[i]:
                raw = re.findall(r"<\|tool_call>.*?<tool_call\|>", full)[-1]
                parsed = tokenizer.parse_response(raw, prefix=prefix, tools=trace["tools"])
                assert parsed["tool_calls"][0]["function"] == h[i]["tool_calls"][0]["function"]
                assert "<|tool_response>response:" in render(tokenizer, h[: i + 2], trace["tools"])
            else:
                parsed = tokenizer.parse_response(h[i]["content"] + "<turn|>", prefix=prefix, tools=trace["tools"])
                assert decode_final(parsed["content"]) == json.loads(h[i]["content"])
            checked += 1
    return checked


def native_batch(model, tokenizer, start, count):
    return play_worlds(model, tokenizer, [(i, generate("dev", i)) for i in range(start, start + count)])


def play_worlds(model, tokenizer, items, *, few_shot=True):
    import torch

    worlds = [w for _, w in items]
    count = len(items)
    schemas = [declarations(w) for w in worlds]
    histories = [prompt(w, few_shot=few_shot) for w in worlds]
    servers = [Server(w) for w in worlds]
    finals = [None] * count
    raw_outputs = [[] for _ in worlds]
    token_ids = [[] for _ in worlds]
    active = list(range(count))
    stops = [tokenizer.convert_tokens_to_ids(t) for t in ("<tool_call|>", "<turn|>", "<eos>", "<|tool_response>")]
    for _ in range(16):
        if not active:
            break
        prefixes = [render(tokenizer, histories[i], schemas[i]) for i in active]
        inputs = tokenizer(prefixes, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs, do_sample=False, max_new_tokens=160, eos_token_id=stops, pad_token_id=tokenizer.pad_token_id
            )
        next_turn = []
        for i, prefix, tokens in zip(active, prefixes, output[:, inputs.input_ids.shape[1] :].tolist(), strict=True):
            ids = generated_ids(tokens, stops)
            raw = tokenizer.decode(ids, skip_special_tokens=False)
            token_ids[i].append(ids)
            raw_outputs[i].append(raw)
            try:
                parsed = tokenizer.parse_response(raw, prefix=prefix, tools=schemas[i])
            except (ValueError, TypeError, KeyError):
                break_message = {"role": "assistant", "content": raw}
                histories[i].append(break_message)
                continue
            calls = parsed.get("tool_calls") or []
            if not calls:
                finals[i] = decode_final(parsed.get("content"))
                histories[i].append({"role": "assistant", "content": parsed.get("content") or ""})
                continue
            histories[i].append({"role": "assistant", "tool_calls": calls})
            for call in calls:
                fn = call["function"]
                reply = servers[i].call(fn["name"], fn.get("arguments"))
                histories[i].append({"role": "tool", "name": fn["name"], "content": json.dumps(reply)})
            next_turn.append(i)
        active = next_turn
    return [
        {
            "seed": items[i][0],
            **verify(s, finals[i]),
            "final": finals[i],
            "messages": histories[i],
            "raw": raw_outputs[i],
            "generated_token_ids": token_ids[i],
        }
        for i, s in enumerate(servers)
    ]


def main():
    import torch
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
    from huggingface_hub import snapshot_download

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cpu-proof", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    def save(name, payload):
        tmp = args.out / (name + ".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(args.out / (name + ".json"))

    opts = dict(repo_id=MODEL, revision=REVISION, token=False)
    snap = snapshot_download(**opts, allow_patterns=["*.json", "*.jinja"])
    tok = AutoTokenizer.from_pretrained(snap, padding_side="left")
    save("preflight", {"native_roundtrips": prove(tok), "revision": REVISION})
    if args.cpu_proof:
        return
    assert torch.cuda.device_count() == 1
    snapshot_download(**opts, allow_patterns=["*.safetensors"])
    model = Gemma4ForConditionalGeneration.from_pretrained(
        snap, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="eager"
    ).eval()
    for start in range(0, 64, 8):
        for arm, run in [("native", native_batch), ("original", evaluate)]:
            begin = time.monotonic()
            rows = run(model, tok, start, 8)
            save(f"{arm}-{start:02}", {"seconds": time.monotonic() - begin, "rows": rows})


if __name__ == "__main__":
    main()
