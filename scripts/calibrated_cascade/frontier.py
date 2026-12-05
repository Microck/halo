"""Hosted-model side of the calibrated cascade: frontier answers with their cost, and checked rewrites of orders.

    python -m scripts.calibrated_cascade.frontier answer --provider nebius --model <id> --price-in 1.32 \\
        --price-out 3.96 --items eval_items.jsonl --out frontier_nebius.jsonl
    python -m scripts.calibrated_cascade.frontier rephrase --provider nebius --model <id> --price-in 0.15 \\
        --price-out 0.60 --orders sft_orders.jsonl --count 300 --out renditions_nebius.jsonl

``answer`` sends each item to a larger hosted model under the task's system prompt, grades the reply and records
the tokens the provider billed. That is the escalation target of the cascade: its accuracy and its dollar cost per
request are measured, not assumed.

``rephrase`` has a hosted model rewrite a generated order in another register (an email, a voicemail, ...). The
label still comes from the calendar code, so a rewrite is kept only when it says the same thing: a second model
(``--checker-model`` on the Mistral API) reads the rewrite back into the order's fields, and every field must
equal the canonical spec. Before that, a rewrite that states a year, a zone abbreviation, a UTC offset or a
public-holiday closure the order does not is dropped (``added_claim``): the read-back compares the order's fields
and would not see an invented call date, a wrong "(EDT)" or "closed on public holidays". Rejected rewrites are written with the reason to ``<out>.rejected.jsonl``.

Keys are read from ``NEBIUS_API_KEY``, ``MISTRAL_API_KEY`` and ``META_API_KEY``. Prices are dollars (euros for
Mistral) per million tokens, passed on the command line and written beside the totals in ``<out>.usage.json``.
A rerun skips the ids already in ``--out``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.calibrated_cascade import build_data
from scripts.calibrated_cascade.common import messages, read_jsonl

PROVIDERS = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "meta": ("https://api.meta.ai/v1", "META_API_KEY"),
}
STYLES = {
    "email": ("an email from a dispatcher to the scheduling desk", "un courriel d'un répartiteur au bureau de planification"),
    "voicemail": ("the transcript of a voicemail left by a site manager", "la transcription d'un message vocal laissé par un chef de site"),
    "chat": ("a short chat message between two colleagues", "un court message de discussion entre deux collègues"),
    "letter": ("a formal letter from a customer", "une lettre formelle d'un client"),
    "handover": ("a shift handover note", "une note de passation d'équipe"),
    "call_summary": ("a summary of a phone call written by an operator", "un compte rendu d'appel téléphonique rédigé par un opérateur"),
}  # fmt: skip
REPHRASE_PROMPT = {
    "en": "Rewrite the work order below as {style}, in English. Keep every fact exactly as it is: each task "
          "identifier, each duration with its unit (business hours, business days or elapsed hours), each "
          "dependency, the reception date, time, time zone and weekday when one is given, the site time zone, the "
          "business hours, the closed days, and the closing question with the time zone it asks for. Do not "
          "compute, correct, add or remove anything: when something is missing or contradictory, leave it missing "
          "or contradictory. Reply with the rewritten order only.\n\n{text}",
    "fr": "Réécris l'ordre de travail ci-dessous sous la forme de {style}, en français. Conserve chaque fait à "
          "l'identique : chaque identifiant de tâche, chaque durée avec son unité (heures ouvrées, jours ouvrés ou "
          "heures réelles), chaque dépendance, la date, l'heure, le fuseau et le jour de la semaine de réception "
          "s'il est donné, le fuseau du site, les horaires d'ouverture, les jours de fermeture et la question "
          "finale avec le fuseau demandé. Ne calcule, ne corrige, n'ajoute et ne retire rien : ce qui manque ou se "
          "contredit doit rester manquant ou contradictoire. Réponds uniquement avec l'ordre réécrit.\n\n{text}",
}  # fmt: skip
EXTRACT_PROMPT = """\
Read the work order below (English or French) and return one JSON object with exactly these keys. Copy what the \
text says; never compute, infer or correct anything.
- "received_local": the reception date and time as "YYYY-MM-DDTHH:MM", or null when the order gives none.
- "received_zone": the reception time zone, one of "UTC", "America/New_York", "Europe/Paris", or null.
- "received_weekday": the weekday the order names for the reception, in English lowercase, or null when it names none.
- "site_zone": the site's time zone, one of the three zone names.
- "report_zone": the time zone the closing question asks for, one of the three zone names.
- "open_hour" and "close_hour": the business hours as integers (24-hour clock).
- "closed_days": the extra closed days as "YYYY-MM-DD" strings, sorted; [] when there are none.
- "target": the identifier of the task the question asks about, or "ALL" when it asks about the whole order.
- "tasks": one object per task the order lists, each with "id", "duration", "after" and "restated_duration". \
A duration is {"amount": <integer>, "unit": "business_hours" | "business_days" | "elapsed_hours"}, or null when \
the order gives none for that task. "after" lists the identifiers the task depends on. "restated_duration" is a \
second statement of that task's duration elsewhere in the order (a note or a reminder), or null.

Work order:
"""
UNITS = {"bh": "business_hours", "bd": "business_days", "eh": "elapsed_hours"}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# What a rewrite may not add: a year (an invented date), a zone abbreviation or a numeric UTC offset (the orders
# name zones as "New York time", "Paris time" and "UTC", and the offset on a given day is the model's work), or a
# closure on public holidays (the site closes on the days the order lists and on no others).
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_HOLIDAY = re.compile(r"\bholidays?\b|\bjours? fériés?", re.IGNORECASE)
_ZONE_CLAIM = re.compile(r"\b(?:E[SD]T|CES?T|GMT|BST|HNE|HAE|HNEC|HAEC)\b|\b(?:UTC|GMT)\s*[+\-\u2212]\s*\d")


class Client:
    """A chat-completions endpoint with retries and a running count of billed tokens."""

    def __init__(self, provider: str, model: str, price_in: float, price_out: float):
        base, key_name = PROVIDERS[provider]
        self.url, self.key, self.model = f"{base}/chat/completions", os.environ[key_name], model
        self.provider, self.price_in, self.price_out = provider, price_in, price_out
        self.tokens_in = self.tokens_out = self.calls = 0
        self._lock = threading.Lock()

    def chat(self, conversation: list[dict], max_tokens: int, json_mode: bool = False) -> tuple[str, float]:
        """The reply text and what the call cost at this client's prices."""
        body = {"model": self.model, "messages": conversation, "max_tokens": max_tokens, "temperature": 0.0}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(self.url, json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})  # fmt: skip
        for attempt in range(6):
            try:
                with urllib.request.urlopen(request, timeout=300) as reply:  # noqa: S310
                    payload = json.load(reply)
                break
            except urllib.error.HTTPError as error:
                # A client error other than a rate limit will not get better on a retry.
                if error.code not in (408, 429) and error.code < 500:
                    raise RuntimeError(f"{self.provider} {error.code}: {error.read()[:300]!r}") from error
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(2**attempt)
        else:
            raise RuntimeError(f"{self.provider}: no reply after 6 attempts")
        usage = payload.get("usage") or {}
        used_in, used_out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        with self._lock:
            self.tokens_in += used_in
            self.tokens_out += used_out
            self.calls += 1
        raw = payload["choices"][0]["message"].get("content")
        if isinstance(raw, list):
            text = "".join(part.get("text", "") for part in raw if isinstance(part, dict) and part.get("type") == "text")
        else:
            text = raw or ""
        return text, (used_in * self.price_in + used_out * self.price_out) / 1e6

    def usage(self) -> dict:
        return {"provider": self.provider, "model": self.model, "calls": self.calls, "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out, "price_in_per_m": self.price_in, "price_out_per_m": self.price_out,
                "cost": round((self.tokens_in * self.price_in + self.tokens_out * self.price_out) / 1e6, 4)}  # fmt: skip


def added_claim(source: str, text: str) -> str | None:
    """``added_year``, ``added_zone_claim`` or ``added_holiday_rule`` when ``text`` states one that ``source``
    does not, else None."""
    if set(_YEAR.findall(text)) - set(_YEAR.findall(source)):
        return "added_year"
    if {" ".join(found.split()) for found in _ZONE_CLAIM.findall(text)} - {
        " ".join(found.split()) for found in _ZONE_CLAIM.findall(source)
    }:
        return "added_zone_claim"
    if _HOLIDAY.search(text) and not _HOLIDAY.search(source):
        return "added_holiday_rule"
    return None


def spec_facts(spec: dict) -> dict:
    """What an order states, in the shape the checker returns. Labels are left out: a rewrite may reword them."""
    received = spec["received"] or {}
    duration = lambda dur: {"amount": dur[0], "unit": UNITS[dur[1]]} if dur else None  # noqa: E731
    return {
        "received_local": received.get("local"),
        "received_zone": received.get("tz"),
        "received_weekday": WEEKDAYS[received["weekday"]] if received.get("weekday") is not None else None,
        "site_zone": spec["site_tz"],
        "report_zone": spec["report_tz"],
        "open_hour": spec["hours"][0],
        "close_hour": spec["hours"][1],
        "closed_days": sorted(spec["closed"]),
        "target": spec["target"],
        "tasks": sorted(
            (
                {
                    "id": task["id"],
                    "duration": duration(task["dur"]),
                    "after": sorted(task["after"]),
                    "restated_duration": duration(task["restated"]),
                }
                for task in spec["tasks"]
            ),
            key=lambda task: task["id"],
        ),  # fmt: skip
    }


def read_back(checker: Client, text: str) -> dict | None:
    """The checker's reading of an order, normalized like ``spec_facts``, or None when it returned no object."""
    reply, _ = checker.chat([{"role": "user", "content": EXTRACT_PROMPT + text}], 1500, json_mode=True)
    try:
        facts = json.loads(reply)
        facts["closed_days"] = sorted(facts.get("closed_days") or [])
        facts["tasks"] = sorted(({**task, "after": sorted(task.get("after") or [])} for task in facts["tasks"]),
                                key=lambda task: task["id"])  # fmt: skip
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None
    return facts


def mismatch(expected: dict, found: dict | None) -> str | None:
    """The first field where a rewrite's read-back differs from the spec, or None when they agree."""
    if found is None:
        return "unreadable"
    for key, value in expected.items():
        if key != "tasks" and found.get(key) != value:
            return key
    theirs = {task.get("id"): task for task in found["tasks"]}
    if set(theirs) != {task["id"] for task in expected["tasks"]}:
        return "task_ids"
    for task in expected["tasks"]:
        for key in ("duration", "after", "restated_duration"):
            if theirs[task["id"]].get(key) != task[key]:
                return f"task_{key}"
    return None


def _pending(path: Path, items: list[dict]) -> list[dict]:
    done = {row["id"] for row in read_jsonl(path)} if path.exists() else set()
    return [item for item in items if item["id"] not in done]


def _run(items: list[dict], work, out: Path, workers: int) -> None:
    """Apply ``work`` to each item and append its row to ``out`` as it finishes, so a stopped run resumes."""
    lock = threading.Lock()

    def one(item: dict) -> None:
        row = work(item)
        with lock, open(out, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, items))


def answer(args: argparse.Namespace) -> None:
    client = Client(args.provider, args.model, args.price_in, args.price_out)
    out = Path(args.out)
    items = _pending(out, [item for path in args.items for item in read_jsonl(path)][: args.count or None])

    def work(item: dict) -> dict:
        reply, cost = client.chat(messages(item["text"]), args.max_tokens)
        verdict = build_data.grade(item, reply)
        return {"id": item["id"], "model": args.model, "response": reply, "cost": cost, **verdict}

    _run(items, work, out, args.workers)
    rows = read_jsonl(out)
    report = {**client.usage(), "items": len(rows), "accuracy": sum(row["correct"] for row in rows) / len(rows),
              "cost_per_1k": 1000 * sum(row["cost"] for row in rows) / len(rows)}  # fmt: skip
    Path(f"{out}.usage.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))  # noqa: T201


def rephrase(args: argparse.Namespace) -> None:
    writer = Client(args.provider, args.model, args.price_in, args.price_out)
    checker = Client("mistral", args.checker_model, args.checker_price_in, args.checker_price_out)
    out, rejected = Path(args.out), Path(f"{args.out}.rejected.jsonl")
    orders = read_jsonl(args.orders)[args.offset : args.offset + args.count]
    done = {row["id"] for path in (out, rejected) if path.exists() for row in read_jsonl(path)}
    lock = threading.Lock()

    def one(item: dict) -> None:
        style = random.Random(f"style-{item['id']}").choice(sorted(STYLES))
        lang = item["spec"]["lang"]
        prompt = REPHRASE_PROMPT[lang].format(style=STYLES[style][lang == "fr"], text=item["text"])
        text, _ = writer.chat([{"role": "user", "content": prompt}], 1200)
        reason = "empty" if not text.strip() else added_claim(item["text"], text)
        reason = reason or mismatch(spec_facts(item["spec"]), read_back(checker, text))
        row = {**item, "text": text.strip(), "source_id": item["id"], "rendition": {"style": style, "by": args.model}}
        with lock, open(rejected if reason else out, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({**row, "rejected": reason} if reason else row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, [item for item in orders if item["id"] not in done]))
    kept = len(read_jsonl(out)) if out.exists() else 0
    dropped = read_jsonl(rejected) if rejected.exists() else []
    reasons: dict[str, int] = {}
    for row in dropped:
        reasons[row["rejected"]] = reasons.get(row["rejected"], 0) + 1
    report = {"writer": writer.usage(), "checker": checker.usage(), "accepted": kept, "rejected": len(dropped),
              "rejected_by_reason": reasons,
              "writer_cost_per_accepted_row": round(writer.usage()["cost"] / kept, 6) if kept else None}  # fmt: skip
    Path(f"{out}.usage.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))  # noqa: T201


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("answer", "rephrase"):
        mode = sub.add_parser(name)
        mode.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
        mode.add_argument("--model", required=True)
        mode.add_argument("--price-in", type=float, required=True, help="per million prompt tokens")
        mode.add_argument("--price-out", type=float, required=True, help="per million completion tokens")
        mode.add_argument("--count", type=int, default=0, help="how many items to take (answer: 0 = all)")
        mode.add_argument("--workers", type=int, default=8)
        mode.add_argument("--out", required=True)
    sub.choices["answer"].add_argument("--items", nargs="+", required=True)
    sub.choices["answer"].add_argument("--max-tokens", type=int, default=4096)
    sub.choices["rephrase"].add_argument("--orders", required=True)
    sub.choices["rephrase"].add_argument("--offset", type=int, default=0)
    sub.choices["rephrase"].add_argument("--checker-model", default="mistral-medium-latest")
    sub.choices["rephrase"].add_argument("--checker-price-in", type=float, default=0.0)
    sub.choices["rephrase"].add_argument("--checker-price-out", type=float, default=0.0)
    args = parser.parse_args()
    {"answer": answer, "rephrase": rephrase}[args.mode](args)


if __name__ == "__main__":
    main()
