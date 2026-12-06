"""Post hoc controls added after the untouched policy evaluation. These do not enter its gates."""

import argparse
import contextlib
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from evaluate import adapter_path, load_base, write_records
from pilot import generated_ids
from smoke import MODEL, REVISION

SOURCES = {
    "math": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet", "MIT"),
    "knowledge": (
        "cais/mmlu",
        "c30699e8356da336a370243923dbaf21066bb9fe",
        "global_facts/test-00000-of-00001.parquet",
        "MIT",
    ),
    "instruction": (
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "ifeval_input_data.jsonl",
        "Apache-2.0",
    ),
}
TYPES = (
    "punctuation:no_comma",
    "startend:quotation",
    "detectable_format:number_bullet_lists",
    "detectable_format:title",
    "detectable_format:json_format",
    "detectable_content:number_placeholders",
)
LIMITS = {"math": 192, "knowledge": 8, "instruction": 384}
PROTOCOL = Path(__file__).resolve().parents[1] / "artifacts/posthoc-protocol.json"


def select(area, file):
    import pyarrow.parquet as pq

    items = []
    if area == "instruction":
        counts = Counter()
        for i, line in enumerate(Path(file).read_bytes().splitlines()):
            row = json.loads(line)
            kinds = row["instruction_id_list"]
            if len(kinds) != 1 or kinds[0] not in TYPES or counts[kinds[0]] >= 8:
                continue
            counts[kinds[0]] += 1
            items.append(dict(index=i, prompt=row["prompt"], expected=[kinds[0], row["kwargs"][0]]))
        assert len(items) == 48
    else:
        for i, row in enumerate(pq.read_table(file).slice(0, 96).to_pylist()):
            if area == "math":
                prompt = (
                    row["question"]
                    + "\nSolve the problem. End with a separate line containing only the numeric answer."
                )
                label = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            else:
                prompt = (
                    row["question"]
                    + "\n"
                    + "\n".join(f"{letter}. {v}" for letter, v in zip("ABCD", row["choices"], strict=True))
                    + "\nAnswer with the letter of the correct choice only."
                )
                label = "ABCD"[row["answer"]]
            items.append(dict(index=i, prompt=prompt, expected=label))
        assert len(items) == 96
    return items


def grade(area, answer, expected):
    s = answer.strip()
    if not s:
        return False
    if area == "math":
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", s.splitlines()[-1].replace(",", ""))
        return bool(nums) and Decimal(nums[-1]) == Decimal(expected)
    if area == "knowledge":
        return s.upper().rstrip(".") == expected
    kind, kw = expected
    if kind == "punctuation:no_comma":
        return "," not in s
    if kind == "startend:quotation":
        return len(s) > 1 and s[0] == s[-1] == '"'
    if kind == "detectable_format:number_bullet_lists":
        return len(re.findall(r"^\s*[-*]\s+\S", s, re.M)) == kw["num_bullets"]
    if kind == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", s))
    if kind == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\[\]\n]+\]", s)) >= kw["num_placeholders"]
    assert kind == "detectable_format:json_format"
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", s, re.S | re.I)
    try:
        json.loads(fence[1] if fence else s)
        return True
    except ValueError:
        return False


def digest(items):
    return hashlib.sha256(
        json.dumps(items, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def run():
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from peft import PeftConfig, PeftModel
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("adapter")
    p.add_argument("--cpu-proof", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    protocol = json.loads(PROTOCOL.read_text())
    adapter = adapter_path(args.adapter)
    PeftConfig.from_pretrained(adapter)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left", token=False)
    items = {}
    for area, (repo, rev, file, _) in SOURCES.items():
        items[area] = select(area, hf_hub_download(repo, file, repo_type="dataset", revision=rev, token=False))
        assert digest(items[area]) == protocol["items"][area]["sha256"]

    def render(item):
        return tok.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )

    if args.cpu_proof:
        for rows in items.values():
            assert all(tok.encode(render(r), add_special_tokens=False) for r in rows)
        write_records(args.out, "proof", [{"counts": {k: len(v) for k, v in items.items()}}])
        return
    model = PeftModel.from_pretrained(load_base(), adapter).eval()
    stops = [tok.convert_tokens_to_ids(x) for x in ("<eos>", "<turn|>")]
    for arm in ("base", "corrected"):
        with model.disable_adapter() if arm == "base" else contextlib.nullcontext():
            for area, rows in items.items():
                for offset in range(0, len(rows), 16):
                    batch = rows[offset : offset + 16]
                    prompts = [render(r) for r in batch]
                    inputs = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
                    with torch.inference_mode():
                        outputs = model.generate(
                            **inputs,
                            do_sample=False,
                            num_beams=1,
                            max_new_tokens=LIMITS[area],
                            eos_token_id=stops,
                            pad_token_id=tok.pad_token_id,
                        )
                    records = []
                    for item, prefix, seq in zip(
                        batch, prompts, outputs[:, inputs.input_ids.shape[1] :].tolist(), strict=True
                    ):
                        ids = generated_ids(seq, stops)
                        text = tok.decode(ids, skip_special_tokens=False)
                        try:
                            answer = tok.parse_response(text, prefix=prefix).get("content") or ""
                        except (TypeError, ValueError, KeyError):
                            answer = ""
                        records.append(
                            dict(
                                **item,
                                answer=answer,
                                raw=text,
                                generated_token_ids=ids,
                                correct=grade(area, answer, item["expected"]),
                            )
                        )
                    write_records(args.out, f"{arm}-{area}-{offset:03d}", records)


if __name__ == "__main__":
    run()
