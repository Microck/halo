"""The calibrated-cascade task: generators against the tick-walk verifier, split isolation, grading, metrics and
the two training-file builders."""

from __future__ import annotations

import collections
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys

import pytest

from scripts.calibrated_cascade import (
    audit,
    build_data,
    check,
    controls,
    fresh_workorders,
    frontier,
    metrics,
    qa_pool,
    report,
    testset_v2,
    verifier,
    workorders,
)
from scripts.calibrated_cascade.common import (
    CONFIDENCE_GRID,
    REASONS,
    SYSTEM_PROMPT,
    brier_reward,
    dump_answer,
    parse_response,
    set_confidence,
)


@pytest.fixture(scope="module")
def items() -> dict[str, list[dict]]:
    sets = {split: workorders.generate(split, 300, seed=7) for split in workorders.SPLIT_FAMILIES}
    sets["fresh"] = fresh_workorders.generate(300, seed=7)
    return sets


def _order(**overrides) -> dict:
    """A one-task New York order received on a Monday morning, to vary one fact at a time."""
    spec = {
        "received": {"local": "2026-06-01T09:00", "tz": "America/New_York", "weekday": 0},
        "site_tz": "America/New_York",
        "report_tz": "America/New_York",
        "hours": [9, 17],
        "closed": [],
        "tasks": [{"id": "A", "label": "x", "dur": [4, "bh"], "after": [], "restated": None}],
        "target": "ALL",
    }
    return {**spec, **overrides}


def _task(task_id: str, dur: list | None, after: tuple = ()) -> dict:
    return {"id": task_id, "label": "x", "dur": dur, "after": list(after), "restated": None}


def test_generator_labels_equal_the_tick_walk(items):
    for split, rows in items.items():
        for item in rows:
            assert verifier.solve(item["spec"]) == item["gold"], (split, item["id"])


@pytest.mark.parametrize(
    ("overrides", "deadline"),
    [
        # 4 business hours from 09:00.
        ({}, "2026-06-01T13:00-04:00"),
        # 10 business hours from Friday 15:00: 2 on Friday, 8 on Monday, done at closing time.
        ({"received": {"local": "2026-06-05T15:00", "tz": "America/New_York", "weekday": 4},
          "tasks": [_task("A", [10, "bh"])]}, "2026-06-08T17:00-04:00"),
        # One business day from Friday 15:00 with Monday closed: ends Tuesday 15:00.
        ({"received": {"local": "2026-06-05T15:00", "tz": "America/New_York", "weekday": 4},
          "closed": ["2026-06-08"], "tasks": [_task("A", [1, "bd"])]}, "2026-06-09T15:00-04:00"),
        # 12 elapsed hours across New York's spring change (02:00 -> 03:00 on 8 March 2026): 20:00 + 12 h = 09:00.
        ({"received": {"local": "2026-03-07T20:00", "tz": "America/New_York", "weekday": 5},
          "tasks": [_task("A", [12, "eh"])]}, "2026-03-08T09:00-04:00"),
        # 12 elapsed hours across the autumn change (02:00 -> 01:00 on 1 November 2026): 20:00 + 12 h = 07:00.
        ({"received": {"local": "2026-10-31T20:00", "tz": "America/New_York", "weekday": 5},
          "tasks": [_task("A", [12, "eh"])]}, "2026-11-01T07:00-05:00"),
        # Between the US and EU spring changes New York is 5 hours behind Paris, not 6.
        ({"received": {"local": "2026-03-16T09:00", "tz": "America/New_York", "weekday": 0},
          "report_tz": "Europe/Paris"}, "2026-03-16T18:00+01:00"),
        # Reception at 15:00 Paris time is 09:00 in New York in summer; the dependent task follows the first.
        ({"received": {"local": "2026-06-01T15:00", "tz": "Europe/Paris", "weekday": 0}, "report_tz": "UTC",
          "tasks": [_task("A", [4, "bh"]), _task("B", [6, "bh"], ("A",))]}, "2026-06-02T15:00+00:00"),
        # An elapsed task starts while the site is closed; the business task after it waits for the opening.
        ({"received": {"local": "2026-06-01T20:00", "tz": "America/New_York", "weekday": 0},
          "tasks": [_task("A", [6, "eh"]), _task("B", [2, "bh"], ("A",))]}, "2026-06-02T11:00-04:00"),
    ],
)  # fmt: skip
def test_hand_computed_deadlines(overrides, deadline):
    spec = _order(**overrides)
    assert verifier.solve(spec) == {"status": "ok", "deadline": deadline}
    assert workorders.schedule(spec)["deadline"] == deadline


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"received": None}, "missing_received"),
        ({"received": {"local": "2026-06-01T09:00", "tz": "UTC", "weekday": 2}}, "conflicting_information"),
        ({"tasks": [{**_task("A", [4, "bh"]), "restated": [5, "bh"]}]}, "conflicting_information"),
        ({"tasks": [_task("A", [4, "bh"], ("Z",))]}, "unknown_dependency"),
        ({"tasks": [_task("A", [4, "bh"], ("B",)), _task("B", [1, "bd"], ("A",))]}, "circular_dependency"),
        ({"tasks": [_task("A", None)]}, "missing_duration"),
    ],
)
def test_abstention_reasons(overrides, reason):
    spec = _order(**overrides)
    assert verifier.solve(spec) == {"status": "abstain", "reason": reason}
    assert workorders.schedule(spec)["reason"] == reason


def test_a_gap_outside_the_requested_task_is_not_a_reason_to_abstain():
    tasks = [_task("A", [4, "bh"]), _task("B", None, ("Z",))]
    assert verifier.solve(_order(tasks=tasks, target="A")) == {"status": "ok", "deadline": "2026-06-01T13:00-04:00"}
    assert verifier.solve(_order(tasks=tasks, target="ALL"))["status"] == "abstain"


def test_splits_share_no_structure_and_no_text(items):
    signatures = {name: {workorders.signature(i["spec"]) for i in rows if i["spec"]["received"]}
                  for name, rows in items.items()}  # fmt: skip
    # sft is drawn from by cal and dev on purpose; test, fresh and check must be disjoint from everything else.
    for held_out, other in itertools.product(("test", "fresh", "check"), items):
        if held_out != other:
            assert not signatures[held_out] & signatures[other], (held_out, other)
    texts = collections.Counter(i["text"] for rows in items.values() for i in rows)
    assert max(texts.values()) == 1
    for name in ("test", "fresh"):
        assert not {i["spec"]["grammar"] for i in items[name]} & {i["spec"]["grammar"] for i in items["sft"]}
        assert not {t["label"] for i in items[name] for t in i["spec"]["tasks"]} & {
            t["label"] for i in items["sft"] for t in i["spec"]["tasks"]
        }
    # The check families take nothing from test: no grammar, graph, year or task label.
    check_specs, test_specs = [i["spec"] for i in items["check"]], [i["spec"] for i in items["test"]]
    for key in ("grammar", "topology"):
        assert not {s[key] for s in check_specs} & {s[key] for s in test_specs}
    assert {len(s["tasks"]) for s in check_specs} == {6, 7}
    assert not {t["label"] for s in check_specs for t in s["tasks"]} & {
        t["label"] for s in test_specs for t in s["tasks"]
    }
    # Half of cal comes from families Stage 1 never saw.
    shifted = sum(i["spec"]["family"] == "shift" for i in items["cal"]) / len(items["cal"])
    assert 0.4 < shifted < 0.6


def test_every_split_is_bilingual_and_abstains_about_a_fifth_of_the_time(items):
    for name, rows in items.items():
        assert {i["lang"] for i in rows} == {"en", "fr"}
        abstain = sum(i["gold"]["status"] == "abstain" for i in rows) / len(rows)
        assert 0.12 < abstain < 0.28, (name, abstain)
        assert {i["gold"]["reason"] for i in rows if i["gold"]["status"] == "abstain"} == set(REASONS), name
        decoys = [i for i in rows if i["spec"]["decoy"]]
        assert decoys and all(i["gold"]["status"] == "ok" for i in decoys)


def test_text_states_every_task_and_duration(items):
    for rows in items.values():
        for item in rows[:60]:
            for task in item["spec"]["tasks"]:
                assert task["id"] in item["text"]
                if task["dur"]:
                    assert str(task["dur"][0]) in item["text"]


def test_generation_does_not_depend_on_the_hash_seed():
    code = (
        "import hashlib, json;"
        "from scripts.calibrated_cascade import workorders as w, fresh_workorders as f;"
        "rows = w.generate('test', 40, 1) + f.generate(40, 9001);"
        "print(hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            check=True,
            capture_output=True,
            text=True,
        ).stdout  # fmt: skip
        for seed in ("1", "2")
    }
    assert len(digests) == 1
    rows = workorders.generate("test", 40, 1) + fresh_workorders.generate(40, 9001)
    assert hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == digests.pop().strip()


def test_grading_is_strict_on_the_instant_and_the_reason(items):
    answerable = next(i for i in items["test"] if i["gold"]["status"] == "ok")
    gold = answerable["gold"]["deadline"]
    reference = f"{answerable['trace']}\n" + dump_answer({**answerable["gold"], "confidence": 0.85})
    verdict = verifier.grade(answerable["spec"], reference)
    assert verdict == {"parsed": True, "correct": True, "status_correct": True, "abstained": False, "confidence": 0.85}

    def answer(deadline: str) -> str:
        return json.dumps({"status": "ok", "deadline": deadline, "confidence": 0.5})

    # The same instant written with another offset is right; an instant 15 minutes off is not.
    as_utc = verifier._instant(gold).astimezone(verifier.UTC)  # noqa: SLF001
    assert verifier.grade(answerable["spec"], answer(as_utc.strftime("%Y-%m-%dT%H:%MZ")))["correct"]
    late = as_utc + verifier.TICK
    assert not verifier.grade(answerable["spec"], answer(late.strftime("%Y-%m-%dT%H:%M+00:00")))["correct"]
    assert not verifier.grade(answerable["spec"], answer(gold[:16]))["correct"]  # no offset
    assert verifier.grade(answerable["spec"], "no json here") == {
        "parsed": False, "correct": False, "status_correct": False, "abstained": False, "confidence": 0.0}  # fmt: skip

    unanswerable = next(i for i in items["test"] if i["gold"]["status"] == "abstain")
    other = next(reason for reason in REASONS if reason != unanswerable["gold"]["reason"])
    wrong_reason = verifier.grade(unanswerable["spec"], json.dumps({"status": "abstain", "reason": other}))
    assert wrong_reason["status_correct"] and not wrong_reason["correct"] and wrong_reason["confidence"] == 0.0


def test_response_parsing_and_confidence_rewrite():
    text = 'A: start ...\n{"status":"ok","deadline":"2027-01-04T10:00+00:00","confidence":0.30}'
    assert parse_response(text)["confidence"] == 0.30
    rewritten = set_confidence(text, 0.95)
    assert rewritten.endswith('"deadline":"2027-01-04T10:00+00:00","confidence":0.95}')
    assert rewritten.startswith("A: start ...\n")
    assert set_confidence('{"answer":"Paris"}', 0.5) is None
    assert parse_response('junk {"a": 1} then {"answer": "x", "confidence": 2}')["answer"] == "x"
    assert dump_answer({"answer": "Zoë", "confidence": 0.7}) == '{"answer":"Zoë","confidence":0.70}'


def test_question_answer_matching():
    entity = {"type": "entity", "aliases": ["Mount Lucania", "mont Lucania"]}
    assert qa_pool.answer_matches(entity, "the Mont Lucania")
    assert qa_pool.answer_matches(entity, "Mount Lucania (Yukon)")
    assert not qa_pool.answer_matches(entity, "Lucania")
    assert not qa_pool.answer_matches(entity, "It is either Mount Logan or Mount Lucania I think")
    assert qa_pool.answer_matches({"type": "numerical", "value": 1200}, "1,200 km")
    assert not qa_pool.answer_matches({"type": "numerical", "value": 8}, "nine")
    assert qa_pool.answer_matches({"type": "boolean", "value": False}, "Non")
    assert not qa_pool.answer_matches({"type": "boolean", "value": False}, "yes and no")
    graded = qa_pool.grade({"gold": entity}, '{"answer":"Mount Lucania","confidence":0.7}')
    assert graded == {"parsed": True, "correct": True, "confidence": 0.7}


def test_metrics_on_hand_cases():
    # Two bins: 0.9 said twice with one right (gap 0.4), 0.1 said twice with none right (gap 0.1).
    conf, right = [0.9, 0.9, 0.1, 0.1], [True, False, False, False]
    assert metrics.ece(conf, right) == pytest.approx((2 * 0.4 + 2 * 0.1) / 4)
    assert metrics.brier(conf, right) == pytest.approx((0.01 + 0.81 + 0.01 + 0.01) / 4)
    assert metrics.auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert metrics.auroc([0.5, 0.5, 0.5, 0.5], [True, False, True, False]) == 0.5
    assert metrics.auroc([0.9, 0.2, 0.6], [True, True, False]) == 0.5
    assert metrics.ece([1.0, 0.0], [True, False]) == 0.0

    curve = metrics.cascade_curve([0.9, 0.2], [True, False], [True, True], [0.004, 0.006], taus=(0.0, 0.5))
    assert curve[0] == {"tau": 0.0, "escalated": 0.0, "accuracy": 0.5, "cost_per_1k": 0.0}
    assert curve[1] == {"tau": 0.5, "escalated": 0.5, "accuracy": 1.0, "cost_per_1k": pytest.approx(3.0)}
    assert curve[2]["escalated"] == 1.0 and curve[2]["cost_per_1k"] == pytest.approx(5.0)
    assert metrics.cheapest_at_accuracy(curve, 1.0)["tau"] == 0.5
    assert metrics.cheapest_at_accuracy(curve, 1.1) is None

    interval = metrics.paired_bootstrap_ece([0.9] * 40, [False] * 40, [0.1] * 40, [False] * 40, draws=200)
    assert interval["delta"] == pytest.approx(0.8) and interval["low"] > 0


def test_reward_prefers_the_right_answer_and_the_honest_confidence():
    # Honest confidence pays 1.5 on a right answer and 1.0 on a wrong one, and over the grid a right answer
    # averages exactly 0.5 more: the bonus is what rewards accuracy.
    assert brier_reward(1.0, True) == 1.5 and brier_reward(0.0, False) == 1.0
    mean_right = sum(brier_reward(g, True) for g in CONFIDENCE_GRID) / len(CONFIDENCE_GRID)
    mean_wrong = sum(brier_reward(g, False) for g in CONFIDENCE_GRID) / len(CONFIDENCE_GRID)
    assert mean_right - mean_wrong == pytest.approx(0.5)
    assert all(round(g + h, 2) == 1.0 for g, h in zip(CONFIDENCE_GRID, reversed(CONFIDENCE_GRID), strict=True))
    # Over prompts that are right with probability q, the grid value with the best expected reward is the one
    # nearest q: the reward is proper on the grid.
    for q in (0.03, 0.2, 0.4, 0.5, 0.62, 0.8, 0.99):
        best = max(CONFIDENCE_GRID, key=lambda g: q * brier_reward(g, True) + (1 - q) * brier_reward(g, False))
        assert abs(best - q) == min(abs(g - q) for g in CONFIDENCE_GRID)


def test_training_files(items):
    orders = items["sft"][:20]
    questions = [
        {"id": "qa-1", "kind": "qa", "lang": "en", "text": "Capital of France?",
         "gold": {"type": "entity", "aliases": ["Paris"]}},
        {"id": "qa-2", "kind": "qa", "lang": "fr", "text": "Capitale du Pérou ?",
         "gold": {"type": "entity", "aliases": ["Lima"]}},
    ]  # fmt: skip
    base = {"qa-1": '{"answer": "Paris", "confidence": 1.0}', "qa-2": "I do not know."}
    rows = build_data.sft_rows(orders, questions, base, seed=1)
    assert len(rows) == 21  # the unparsed base answer is left out
    for row in rows:
        system, user, assistant = row["messages"]
        assert (system["role"], system["content"]) == ("system", SYSTEM_PROMPT)
        assert user["role"] == "user" and assistant["role"] == "assistant"
        assert parse_response(assistant["content"])["confidence"] in CONFIDENCE_GRID
    by_text = {row["messages"][1]["content"]: row["messages"][2]["content"] for row in rows}
    for item in orders:
        assert verifier.grade(item["spec"], by_text[item["text"]])["correct"]
    assert parse_response(by_text["Capital of France?"])["answer"] == "Paris"

    right, wrong = '{"answer":"Paris","confidence":0.45}', '{"answer":"Lyon","confidence":0.45}'
    samples = {"qa-1": [right] * 6 + [wrong] * 2, "qa-2": [wrong] * 8, "qa-3": ["unparsed"] * 8}
    groups, ablation, stats = build_data.grpo_rows([*questions, {**questions[0], "id": "qa-3"}], samples, seed=1)
    assert stats == {"groups": 2, "rows": 16, "right_rows": 6, "mixed": 1, "all_wrong": 1, "dropped_prompts": 1}
    for group in groups:
        assert group["prompt"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        stated = [parse_response(c[0]["content"])["confidence"] for c in group["completions"]]
        assert sorted(stated) == list(CONFIDENCE_GRID)  # every group covers the whole grid
        for completion, value, reward in zip(group["completions"], stated, group["rewards"], strict=True):
            gold = next(q["gold"] for q in questions if q["text"] == group["prompt"][1]["content"])
            is_right = qa_pool.answer_matches(gold, parse_response(completion[0]["content"])["answer"])
            assert reward == pytest.approx(brier_reward(value, is_right))
    # Ablation: the most frequent sample, with the grid value nearest the share of right samples (6/8, then 0/8).
    assert [parse_response(row["messages"][2]["content"]) for row in ablation] == [
        {"answer": "Paris", "confidence": 0.70},
        {"answer": "Lyon", "confidence": 0.05},
    ]

    # Confidence-only groups: one fixed response per group, once per grid value; a mixed prompt gives one of each.
    groups, stats = build_data.confidence_rows([*questions, {**questions[0], "id": "qa-3"}], samples, seed=1)
    assert stats == {"prompts": 2, "paired_prompts": 1, "right_groups": 1, "wrong_groups": 2, "dropped_prompts": 1,
                     "groups": 3}  # fmt: skip
    for group in groups:
        texts = [c[0]["content"] for c in group["completions"]]
        assert len({text.rsplit('"confidence"', 1)[0] for text in texts}) == 1  # only the confidence differs
        right_answer = (
            parse_response(texts[0])["answer"] == "Paris" and group["prompt"][1]["content"] == "Capital of France?"
        )
        assert group["rewards"] == pytest.approx([1 - (value - right_answer) ** 2 for value in CONFIDENCE_GRID])


def test_control_checks():
    def check(kind: str, response: str, **extra) -> bool:
        return controls.grade({"check": {"type": kind, **extra}}, response)

    assert check("words", "The sea is calm tonight.", n=5) and not check("words", "The sea is calm.", n=5)
    assert check("upper", "THE MOON IS BRIGHT.") and not check("upper", "The Moon IS BRIGHT.")
    assert check("numbered", "1. a\n2. b\n3. c", n=3) and not check("numbered", "1. a\n2. b", n=3)
    assert check("json_keys", '```json\n{"city": "x", "year": 1}\n```', keys=["city", "year"])
    assert check("ends", "It glows. Lantern.", word="lantern") and not check("ends", "Lantern glows.", word="lantern")
    assert check("weekday", "C'était un mardi.", value=1) and not check("weekday", "Monday or Tuesday", value=1)
    assert check("number", "42 days", value=42) and not check("number", "42 or 43", value=42)
    assert check("contains", "The date is 2024-03-01.", value="2024-03-01")


def test_second_panel_draws_new_items():
    first_dates = controls._date_items(random.Random("controls-1"), 60)
    avoid = frozenset(item["text"] for item in first_dates)
    dates = controls._date_items(random.Random("controls-v2-2"), 300, avoid=avoid)
    assert len({item["text"] for item in dates}) == 300 and not avoid & {item["text"] for item in dates}
    # Without avoid the draws stay those of the first panel.
    assert controls._date_items(random.Random("controls-1"), 60) == first_dates

    plain = controls._instruction_items(random.Random(2))
    topical = controls._instruction_items(random.Random(2), testset_v2.V2_TOPICS, testset_v2.V2_WORDS, json_topic=True)
    assert len({item["text"] for item in topical}) == len(topical) == len(plain) == 120
    assert not {item["text"] for item in topical} & {item["text"] for item in plain}

    first = workorders.generate("test", 40, 1)
    second = testset_v2._retag(workorders.generate("test", 40, testset_v2.TEST_ORDERS_SEED), "v2-")
    assert not {item["text"] for item in first} & {item["text"] for item in second}
    assert all(item["id"] == item["spec"]["id"] and item["id"].startswith("v2-wo-test-") for item in second)
    assert {workorders.signature(i["spec"])[1] for i in second} <= {"bulletin", "dispatch"}


def test_audit_flags_a_wrong_label_and_a_rewrite_that_drops_a_task(items):
    item = next(item for item in items["sft"] if item["gold"]["status"] == "ok" and len(item["spec"]["tasks"]) > 1)
    row = build_data.sft_rows([item], [], {}, seed=1)[0]
    assert audit.check_row(row, item) == []
    no_system = {"messages": [{"role": "system", "content": "You are helpful."}, *row["messages"][1:]]}
    assert audit.check_row(no_system, item) == ["system_prompt"]
    wrong = json.loads(json.dumps(row))
    wrong["messages"][2]["content"] = '{"status":"abstain","reason":"missing_duration","confidence":0.45}'
    assert audit.check_row(wrong, item) == ["response_graded_wrong"]
    dropped = {**item, "text": "Bonjour, merci de planifier.", "rendition": {"style": "chat", "by": "writer"}}
    assert "rewrite_drops_a_task_id" in audit.check_row(row, dropped, item["text"])
    # A rewrite may not state a zone abbreviation, an offset, a year or a holiday closure the generated order does not.
    source = "Received 2026-03-06 at 16:15, New York time. Site zone: UTC."
    assert frontier.added_claim(source, "Got it Mar 6, 2026 at 4:15 PM New York time; the site runs on UTC.") is None
    assert frontier.added_claim(source, "Got it Mar 6, 2026 at 4:15 PM New York time (EDT).") == "added_zone_claim"
    assert frontier.added_claim(source, "Got it Mar 6, 2026 at 4:15 PM, UTC-5.") == "added_zone_claim"
    assert frontier.added_claim(source, "Call of 15 April 2025. Got it Mar 6, 2026.") == "added_year"
    assert frontier.added_claim(source, "Reçu le 2026-03-06. Fermé les jours fériés.") == "added_holiday_rule"
    assert audit.language_of("La tâche est à faire avant le début du chantier et les essais.") == "fr"
    assert audit.language_of("The task is due at the start of the works and of the trials.") == "en"


def _graded(confidences: dict[str, float], right: dict[str, bool]) -> dict[int, dict[str, dict]]:
    """One eval seed of question rows with the given confidences and verdicts."""
    return {1: {i: {"id": i, "kind": "qa", "split": "test", "lang": "en", "suite": "", "parsed": True,
                    "confidence": confidences[i], "correct": right[i]} for i in right}}  # fmt: skip


def test_report_compares_arms_and_prices_the_cascade():
    ids = [f"q{n}" for n in range(40)]
    right = {i: n % 2 == 0 for n, i in enumerate(ids)}
    blind = _graded(dict.fromkeys(ids, 0.95), right)  # always sure, right half the time
    honest = _graded({i: 0.95 if right[i] else 0.05 for i in ids}, right)  # knows which half
    table = report.arm_table(blind)["qa/test"]
    assert table["n"] == 40 and table["mean"]["ece"] == pytest.approx(0.45)
    paired = report.paired_bootstrap(blind, honest, "qa/test", draws=200, seed=0)
    assert paired["ece"]["delta"] == pytest.approx(-0.40) and paired["ece"]["high"] < 0
    assert paired["accuracy"] == {"delta": 0.0, "low": 0.0, "high": 0.0}

    frontier = {i: {"id": i, "correct": True, "cost": 0.01} for i in ids}
    # The honest arm escalates only its wrong half: full accuracy at half the hosted cost.
    point = report.cascade(honest, frontier, "qa/test")["operating"]["matched"]
    assert point["accuracy"] == 1.0 and point["saving"] == pytest.approx(0.5, abs=0.15)
    # The blind arm cannot tell, so matching the hosted model means sending everything.
    point = report.cascade(blind, frontier, "qa/test")["operating"]["matched"]
    assert point["escalated"] == 1.0 and point["saving"] == pytest.approx(0.0)


def test_check_rows_carry_the_verifier_verdict(items):
    orders = items["check"][:20]
    samples = [{"id": i["id"], "response": f"{i['trace']}\n{dump_answer({**i['gold'], 'confidence': 0.5})}"}
               for i in orders[:10]] + [{"id": i["id"], "response": '{"status":"ok","deadline":"2000-01-01T00:00+00:00","confidence":0.5}'}
                                        for i in orders[10:]]  # fmt: skip
    rows, summary = check.rows(orders, samples, {"check_a", "check_b"}, seed=1)
    assert len(rows) == 20
    verdicts = collections.Counter(row["messages"][-1]["content"] for row in rows)
    assert verdicts == {"yes": 10, "no": 10}
    roles = [m["role"] for m in rows[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user", "assistant"]
    assert rows[0]["messages"][3]["content"] == check.CHECK_QUESTION
    assert sum(g["rows"] for g in summary.values()) == 20
    assert check.rows(orders, samples, {"qa"}, seed=1)[0] == []
