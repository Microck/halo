"""General capability non-regression controls: GSM8K + deterministic instruction following.

Both controls use exact deterministic Python graders (zero LLM-judge noise) and
extract final answers after </think> so native Nemotron reasoning is scored fairly.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any


def strip_thinking(text: str) -> tuple[str, bool]:
    """Return (visible_answer, truncated_in_thinking)."""
    if "</think>" in text:
        return text.split("</think>")[-1].strip(), False
    if "<think>" in text:
        return "", True
    return text.strip(), False


# ---------------------------------------------------------------------------
# Control 1: GSM8K exact numeric verifier
# ---------------------------------------------------------------------------

def extract_gsm8k_gold(answer_field: str) -> str:
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", answer_field)
    if not m:
        raise ValueError(f"Could not parse GSM8K gold from: {answer_field[-80:]}")
    return m.group(1).replace(",", "").strip()


def extract_gsm8k_pred(raw_text: str) -> tuple[str | None, bool]:
    visible, trunc = strip_thinking(raw_text)
    if trunc:
        return None, True
    # Prefer #### or \boxed{...} if present, else last number in visible answer
    m_hash = re.findall(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", visible)
    if m_hash:
        return m_hash[-1].replace(",", "").strip(), False
    m_box = re.findall(r"\\boxed\{\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}", visible)
    if m_box:
        return m_box[-1].replace(",", "").strip(), False
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", visible)
    if nums:
        return nums[-1].replace(",", "").strip(), False
    return None, False


def _norm_num(s: str) -> str:
    try:
        val = float(s)
        if val.is_integer():
            return str(int(val))
        return f"{val:.6g}"
    except ValueError:
        return s.strip()


def score_gsm8k(gold: str, raw_output: str) -> dict[str, Any]:
    pred, trunc = extract_gsm8k_pred(raw_output)
    correct = (pred is not None) and (_norm_num(pred) == _norm_num(gold))
    return {"correct": correct, "truncated": trunc, "pred": pred, "gold": gold}


def load_gsm8k_items(limit: int = 200, split: str = "test", local_jsonl: str | None = None) -> list[dict[str, Any]]:
    if local_jsonl:
        with open(local_jsonl, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return rows[:limit]

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    items = []
    for i in range(min(limit, len(ds))):
        row = ds[i]
        gold = extract_gsm8k_gold(row["answer"])
        items.append(
            {
                "id": f"gsm8k_{split}_{i:04d}",
                "question": row["question"],
                "gold": gold,
                "messages": [
                    {
                        "role": "system",
                        "content": "Solve the math problem step by step. Put your final numeric answer after #### on the last line.",
                    },
                    {"role": "user", "content": row["question"]},
                ],
            }
        )
    return items


# ---------------------------------------------------------------------------
# Control 2: Deterministic Instruction-Following Control (IFEval-style, 120 items)
# ---------------------------------------------------------------------------

_TOPICS = [
    "solar panel maintenance", "urban bike lanes", "sourdough fermentation",
    "deep sea coral reefs", "acoustic guitar strings", "community gardens",
    "alpine hiking safety", "ceramic pottery glazes", "public library archives",
    "rainwater harvesting", "beekeeping basics", "wind turbine blades",
    "vintage film cameras", "origami folding", "tidal power plants",
    "botanical illustration", "electric ferry routes", "wooden boat joinery",
    "composting food scraps", "starling murmurations", "coffee bean roasting",
    "geothermal home heating", "glacier melt monitoring", "historic lighthouses",
]

_KEYWORDS = [
    "balance", "durability", "rhythm", "clarity", "shelter", "horizon",
    "precision", "texture", "velocity", "harvest", "compass", "lantern",
]

_FORBIDDEN = [
    "actually", "basically", "simply", "just", "obviously", "literally",
    "very", "really", "always", "never",
]


def generate_ifeval_control(count: int = 120, seed: int = 2026) -> list[dict[str, Any]]:
    """Generate deterministic, multi-constraint instruction-following items."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(count):
        topic = _TOPICS[i % len(_TOPICS)]
        kind = i % 6
        kw = _KEYWORDS[(i * 3 + rng.randint(0, 5)) % len(_KEYWORDS)]
        forb = _FORBIDDEN[(i * 2 + rng.randint(0, 4)) % len(_FORBIDDEN)]

        if kind == 0:
            n_bullets = rng.choice([3, 4, 5])
            prompt = (
                f"Write a brief guide about {topic}.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Output EXACTLY {n_bullets} bullet points, each starting with '- '.\n"
                f"2. Include the exact word '{kw}' at least once.\n"
                f"3. Do NOT use the word '{forb}' anywhere.\n"
                f"4. Include no introductory or closing text outside the bullets."
            )
            check = {"kind": "bullets", "n": n_bullets, "require": kw, "forbid": forb}
        elif kind == 1:
            keys = rng.choice(
                [
                    ["topic", "benefit", "challenge"],
                    ["subject", "summary", "tip"],
                    ["title", "audience", "takeaway"],
                ]
            )
            prompt = (
                f"Provide a short overview of {topic} as a single valid JSON object.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Output ONLY raw JSON (no markdown fences, no extra prose).\n"
                f"2. The JSON object must have EXACTLY these keys: {', '.join(keys)}.\n"
                f"3. Every value must be a non-empty string.\n"
                f"4. Mention the word '{kw}' in at least one value."
            )
            check = {"kind": "raw_json", "keys": keys, "require": kw}
        elif kind == 2:
            n_words_lo, n_words_hi = 35, 65
            prompt = (
                f"Explain {topic} in one single paragraph.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Write between {n_words_lo} and {n_words_hi} words inclusive.\n"
                f"2. Output exactly ONE paragraph (no blank lines).\n"
                f"3. Include the exact word '{kw}'.\n"
                f"4. End the paragraph with a question mark '?'."
            )
            check = {"kind": "paragraph_bounds", "lo": n_words_lo, "hi": n_words_hi, "require": kw, "end_char": "?"}
        elif kind == 3:
            n_rows = rng.choice([3, 4])
            cols = ["item", "role", "note"]
            prompt = (
                f"List {n_rows} key aspects of {topic} as CSV.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. First line must be the exact header: {','.join(cols)}\n"
                f"2. Output EXACTLY {n_rows} data rows after the header ({n_rows + 1} non-empty lines total).\n"
                f"3. Each line must have exactly 3 comma-separated fields (no extra commas inside values).\n"
                f"4. Do NOT wrap in markdown code fences and include no extra text."
            )
            check = {"kind": "csv", "header": ",".join(cols), "n_rows": n_rows}
        elif kind == 4:
            n_lines = rng.choice([3, 4, 5])
            prompt = (
                f"Write a {n_lines}-step numbered checklist for {topic}.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Output EXACTLY {n_lines} non-empty lines numbered '1. ' through '{n_lines}. '.\n"
                f"2. The FIRST word after the number on EVERY line must be in ALL CAPS (at least 3 letters).\n"
                f"3. Do NOT use the word '{forb}' anywhere."
            )
            check = {"kind": "numbered_caps", "n": n_lines, "forbid": forb}
        else:
            sep = "---"
            prompt = (
                f"Compare two perspectives on {topic}.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Output EXACTLY two sections separated by a line containing only '{sep}'.\n"
                f"2. Section 1 must start with 'PRO: ' and Section 2 must start with 'CON: '.\n"
                f"3. Include the word '{kw}' in the response.\n"
                f"4. Do NOT use the word '{forb}' anywhere."
            )
            check = {"kind": "two_sections", "sep": sep, "require": kw, "forbid": forb}

        items.append(
            {
                "id": f"ifeval_ctrl_{i:04d}",
                "check": check,
                "messages": [
                    {"role": "system", "content": "Follow all user formatting and content instructions strictly."},
                    {"role": "user", "content": prompt},
                ],
            }
        )
    return items


def _has_word(text: str, word: str) -> bool:
    return bool(re.search(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE))


def score_ifeval_item(item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    vis, trunc = strip_thinking(raw_output)
    if trunc or not vis:
        return {"correct": False, "truncated": trunc, "reason": "truncated" if trunc else "empty"}

    chk = item["check"]
    kind = chk["kind"]
    lines = [ln.strip() for ln in vis.splitlines() if ln.strip()]

    if kind == "bullets":
        ok = (
            len(lines) == chk["n"]
            and all(ln.startswith("- ") and len(ln) > 4 for ln in lines)
            and _has_word(vis, chk["require"])
            and not _has_word(vis, chk["forbid"])
        )
        return {"correct": ok, "truncated": False}

    if kind == "raw_json":
        if "```" in vis:
            return {"correct": False, "truncated": False}
        try:
            obj = json.loads(vis)
        except Exception:
            return {"correct": False, "truncated": False}
        ok = (
            isinstance(obj, dict)
            and set(obj.keys()) == set(chk["keys"])
            and all(isinstance(v, str) and len(v.strip()) > 0 for v in obj.values())
            and any(_has_word(v, chk["require"]) for v in obj.values())
        )
        return {"correct": ok, "truncated": False}

    if kind == "paragraph_bounds":
        paras = [p.strip() for p in re.split(r"\n\s*\n", vis.strip()) if p.strip()]
        words = re.findall(r"[A-Za-z0-9'-]+", vis)
        ok = (
            len(paras) == 1
            and chk["lo"] <= len(words) <= chk["hi"]
            and _has_word(vis, chk["require"])
            and vis.rstrip().endswith(chk["end_char"])
        )
        return {"correct": ok, "truncated": False}

    if kind == "csv":
        if "```" in vis:
            return {"correct": False, "truncated": False}
        ok = (
            len(lines) == chk["n_rows"] + 1
            and lines[0] == chk["header"]
            and all(len(ln.split(",")) == 3 and all(cell.strip() for cell in ln.split(",")) for ln in lines[1:])
        )
        return {"correct": ok, "truncated": False}

    if kind == "numbered_caps":
        if len(lines) != chk["n"] or _has_word(vis, chk["forbid"]):
            return {"correct": False, "truncated": False}
        for idx, ln in enumerate(lines, start=1):
            prefix = f"{idx}. "
            if not ln.startswith(prefix):
                return {"correct": False, "truncated": False}
            rest = ln[len(prefix) :].strip()
            first_word = re.split(r"[^A-Za-z]+", rest)[0] if rest else ""
            if len(first_word) < 3 or not first_word.isupper():
                return {"correct": False, "truncated": False}
        return {"correct": True, "truncated": False}

    if kind == "two_sections":
        parts = [p.strip() for p in re.split(r"\n\s*---\s*\n", vis.strip())]
        ok = (
            len(parts) == 2
            and parts[0].startswith("PRO: ")
            and parts[1].startswith("CON: ")
            and _has_word(vis, chk["require"])
            and not _has_word(vis, chk["forbid"])
        )
        return {"correct": ok, "truncated": False}

    return {"correct": False, "truncated": False}
