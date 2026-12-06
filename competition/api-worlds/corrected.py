"""Generate counterfactual rule/permission worlds and render exactly one deployment turn per training row."""

import argparse
import collections
import hashlib
import json
import random
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

from cohorts import confirmation_worlds, content_shingles, evaluation_worlds, fingerprint
from fresh import generate_fresh
from native import native_trace
from pilot import render
from worlds import generate

RULES = ("latest amendment", "specificity first", "highest numeric priority")


def training_worlds():
    for group in range(200):
        rng = random.Random(f"policy-correction/{group}")
        while True:
            w = generate("train", rng.getrandbits(48))
            q = w.request
            q["target"] = rng.choice(w.records)["label"]
            q["scopes"] = ["read", "write"]
            day = date.fromisoformat(q["date"])
            priorities = rng.sample(range(1, 32), len(w.clauses))
            for i, c in enumerate(w.clauses):
                start = day + timedelta(days=rng.choice([-60, -30, -7, -1, 0, 1]))
                end = start + timedelta(days=rng.choice([1, 7, 30, 90]))
                w.clauses[i] = replace(
                    c,
                    starts=str(start),
                    ends=str(end),
                    priority=priorities[i],
                    permit=rng.choice([True, False]),
                )
            if not any(c.applies(q) for c in w.clauses):
                continue
            winners = [replace(w, precedence=r).ruling() for r in RULES]
            if group % 5 != 0 and len({c.permit for c in winners}) != 2:
                continue
            break
        if group % 3 == 1:
            w.routes["attest"] = w.routes["inspect"].replace("inspect", "attest")
            w.fields["seal"] = "seal"
        if group % 3 == 2:
            q["quantity"] = rng.randint(1, 8)
            w.fields["quantity"] = "units"
        for rule in RULES:
            for flip in (False, True):
                req = q.copy()
                clauses = [replace(c, permit=c.permit ^ flip) for c in w.clauses]
                v = replace(w, request=req, precedence=rule, clauses=clauses)
                if group >= 180:
                    winner = v.ruling()
                    clauses[clauses.index(winner)] = replace(winner, permit=True)
                    if flip:
                        req["scopes"] = ["read"]
                    else:
                        req["target"] = "unlisted-" + req["target"]
                yield v


def render_rows(tok, w):
    trace = native_trace(w)
    msgs, tools = trace["messages"], trace["tools"]
    for i, msg in enumerate(msgs):
        if msg["role"] != "assistant":
            continue
        prefix = render(tok, msgs[:i], tools)
        extended = tok.apply_chat_template(msgs[: i + 1], tools=tools, tokenize=False, enable_thinking=False)
        history = prefix
        if not extended.startswith(prefix):
            assert i == 2 and prefix.endswith("<|channel>thought\n<channel|>")
            history = prefix.removesuffix("<|channel>thought\n<channel|>")
        assert extended.startswith(history)
        answer = extended[len(history) :].removesuffix("<|tool_response>").removesuffix("\n")
        parsed = tok.parse_response(answer, prefix=prefix, tools=tools)
        if "tool_calls" in msg:
            assert parsed["tool_calls"][0]["function"] == msg["tool_calls"][0]["function"]
        else:
            assert json.loads(parsed["content"]) == json.loads(msg["content"])
        ids = tok.encode(prefix, add_special_tokens=False)
        target = tok.encode(answer, add_special_tokens=False)
        assert ids + target == tok.encode(prefix + answer, add_special_tokens=False) and target
        yield {"input_ids": ids + target, "labels": [-100] * len(ids) + target}


def build(out, tok):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("train.jsonl", "receipt.json")):
        raise FileExistsError("Choose a new corrected dataset directory")
    old = [generate("dev", i) for i in range(64)]
    old.extend(w for s in (1, 2, 3) for _, _, w in evaluation_worlds(s))
    old.extend(w for cohort in confirmation_worlds().values() for _, w in cohort)
    spec = json.loads((Path(__file__).resolve().parents[1] / "artifacts/corrected-protocol.json").read_text())
    final = [generate_fresh(i) for s in spec["seeds"] for i in range(200 * s, 200 * s + 200)]
    hashes = {fingerprint(w) for w in old}
    assert len({fingerprint(w) for w in final} - hashes) == 600
    hashes.update(map(fingerprint, final))
    features = [content_shingles(w) for w in old + final]
    counts = collections.Counter()
    closest = 0
    rows = tokens = targets = longest = 0
    p = out / "train.jsonl"
    with p.open("w") as stream:
        for w in training_worlds():
            assert fingerprint(w) not in hashes
            sh = content_shingles(w)
            for other in features:
                n = len(sh & other)
                closest = max(closest, n / (len(sh) + len(other) - n))
            assert closest < 0.80
            decision = json.loads(native_trace(w)["messages"][-1]["content"])["decision"]
            group = "permit" if decision == "apply" else "other" if w.ruling().permit else "denied"
            disagreement = len({replace(w, precedence=r).ruling().permit for r in RULES}) > 1
            counts[f"{w.precedence}/{group}/disagreement={disagreement}"] += 1
            for row in render_rows(tok, w):
                length = len(row["labels"])
                longest = max(longest, length)
                tokens += length
                rows += 1
                targets += sum(i != -100 for i in row["labels"])
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    with p.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {
        "worlds": sum(counts.values()),
        "rows": rows,
        "input_tokens": tokens,
        "supervised_tokens": targets,
        "max_length": longest,
        "counts": counts,
        "sha256": digest,
        "exact_matches": 0,
        "near_matches": 0,
        "max_fivegram_jaccard": closest,
        "comparisons": (sum(counts.values())) * len(features),
        "final_population_sha256": hashlib.sha256("".join(map(fingerprint, final)).encode()).hexdigest(),
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    build(args.out, AutoTokenizer.from_pretrained(args.tokenizer))
