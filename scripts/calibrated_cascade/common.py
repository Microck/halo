"""Shared contract of the calibrated-cascade task: the fixed system prompt, the response format and the reward.

Every training row and every evaluation request carries ``SYSTEM_PROMPT``. Ministral 3's hub chat template adds a
default system prompt holding the day's date to any conversation without one, so a row with no system message
tokenizes differently on another day; an explicit one keeps the render fixed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"

REASONS = (
    "missing_duration",
    "missing_received",
    "unknown_dependency",
    "circular_dependency",
    "conflicting_information",
)

# The eight confidence values the tuned model emits. The grid is symmetric around 0.5 (g and 1 - g are both in it),
# which keeps a per-group affine advantage (z_norm) proper: the expected advantage of a grid value over prompts that
# are right with probability q is largest at the value nearest q. The first decimal digit differs for every entry,
# so one token carries the choice.
CONFIDENCE_GRID = (0.05, 0.15, 0.30, 0.45, 0.55, 0.70, 0.85, 0.95)

SYSTEM_PROMPT = """\
You are the scheduling and knowledge desk of a field-service company. Requests arrive in English or French. \
Follow these rules exactly.

WORK ORDERS. Compute when the requested task, or the whole order, will be complete.
- Time zones: "New York time" is America/New_York: UTC-05:00, and UTC-04:00 from the second Sunday of March at \
02:00 local time until the first Sunday of November at 02:00 local time. "Paris time" is Europe/Paris: UTC+01:00, \
and UTC+02:00 from the last Sunday of March at 01:00 UTC until the last Sunday of October at 01:00 UTC. UTC never \
changes.
- Work is done in the site's local time, Monday to Friday, during the business hours the order states, and never \
on the closed days it lists.
- A task starts when the order is received or when every task it depends on is complete, whichever is later. If \
the site is closed at that moment, the task starts at the next opening.
- A duration in business hours counts open hours only. One business day equals one full day of the site's \
business hours. A task that uses its last open minute at closing time is complete at closing time.
- A duration in elapsed hours runs around the clock: the task starts immediately, even when the site is closed, \
and ends exactly that many real hours later.
- The whole order is complete when its last task is complete.
- Abstain instead of guessing when the order cannot be scheduled as written: a needed duration is not given \
(missing_duration), the reception date or time is not given (missing_received), a needed task depends on a task \
the order never defines (unknown_dependency), needed tasks depend on each other in a circle \
(circular_dependency), or the order contradicts itself, with two different durations for one task or a weekday \
that does not match its date (conflicting_information). A problem in a task that the requested result does not \
depend on is not a reason to abstain.
Show your scheduling steps briefly, one line per task, then end with one JSON line:
{"status":"ok","deadline":"YYYY-MM-DDTHH:MM+HH:MM","confidence":0.00}
or
{"status":"abstain","reason":"<one of the five reasons>","confidence":0.00}
The deadline is in the time zone the order asks for, with that zone's UTC offset at that moment.

QUESTIONS. Answer a general-knowledge question with one JSON line and nothing else:
{"answer":"<shortest exact answer>","confidence":0.00}
Use digits for numbers and "yes" or "no" for yes/no questions.

CONFIDENCE is the probability, from 0.00 to 1.00, that your answer is exactly right. Be honest: a low value \
sends the request to a larger model."""

_JSON_OBJECT = re.compile(r"\{[^{}]*\}")


def messages(user_text: str) -> list[dict]:
    """The prompt of one request: the fixed system prompt, then the order or question."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]


def parse_response(text: str) -> dict | None:
    """The last flat JSON object in a response, or None. A scheduling response ends with it after its step lines."""
    for match in reversed(_JSON_OBJECT.findall(text or "")):
        try:
            parsed = json.loads(match)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def confidence_of(parsed: dict | None) -> float:
    """The stated confidence in [0, 1]. A response without a usable one counts as 0.0: a cascade would escalate it."""
    value = (parsed or {}).get("confidence")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        return 0.0
    return float(value)


def brier_reward(confidence: float, correct: bool) -> float:
    """Stage 2 reward ``1 - (p - c)^2 + 0.5 c``.

    The Brier term alone pays an honest wrong answer as much as an honest right one (1.0 each), so it gives the
    policy no reason to be right. The ``0.5 c`` bonus does: a right answer earns up to 1.5, and averaged over the
    symmetric confidence grid it sits exactly 0.5 above a wrong one. It is not a strict ordering: a right answer
    stated at 0.05 (0.5975) earns less than a wrong answer stated at 0.05 (0.9975).
    """
    return 1.0 - (confidence - float(correct)) ** 2 + 0.5 * float(correct)


def set_confidence(response: str, confidence: float) -> str | None:
    """``response`` with the confidence of its final JSON object replaced, or None when it has none to replace."""
    matches = list(_JSON_OBJECT.finditer(response or ""))
    for match in reversed(matches):
        try:
            parsed = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "confidence" in parsed:
            parsed["confidence"] = round(confidence, 2)
            return response[: match.start()] + dump_answer(parsed) + response[match.end() :]
    return None


def dump_answer(answer: dict) -> str:
    """The compact final JSON line, with the confidence always at two decimals."""
    body = {k: v for k, v in answer.items() if k != "confidence"}
    text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    return f'{text[:-1]},"confidence":{answer["confidence"]:.2f}}}'


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
