"""Exact calendar verifier and response grader for work orders.

``solve`` recomputes an order's result from its canonical spec without the generator's arithmetic: it walks real
time in 15-minute ticks and asks, tick by tick, whether the site is open. Every quantity of the task (reception
times, opening hours, durations, DST changes) falls on that grid, so the walk is exact. The generators' labels
must equal it (``tests/cpu/data/test_calibrated_cascade.py``), and ``fresh_workorders.py`` takes its labels from it.

``grade`` scores a model response against a spec: strict correctness is the right status with the exact instant
(any equivalent UTC offset passes) or the exact abstention reason.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from scripts.calibrated_cascade.common import confidence_of, parse_response

TICK = timedelta(minutes=15)


def _needed(spec: dict) -> list[dict]:
    if spec["target"] == "ALL":
        return list(spec["tasks"])
    by_id = {task["id"]: task for task in spec["tasks"]}
    keep: set[str] = set()
    frontier = {spec["target"]}
    while frontier:
        keep |= frontier
        frontier = {dep for task_id in frontier for dep in by_id[task_id]["after"] if dep in by_id} - keep
    return [task for task in spec["tasks"] if task["id"] in keep]


def _has_cycle(tasks: list[dict]) -> bool:
    """Depth-first search for a back edge among ``tasks``."""
    by_id = {task["id"]: task for task in tasks}
    state: dict[str, int] = {}

    def visit(task_id: str) -> bool:
        if state.get(task_id) == 1:
            return True
        if state.get(task_id) == 2 or task_id not in by_id:
            return False
        state[task_id] = 1
        found = any(visit(dep) for dep in by_id[task_id]["after"])
        state[task_id] = 2
        return found

    return any(visit(task_id) for task_id in by_id)


def defect_of(spec: dict) -> str | None:
    """The reason an order cannot be scheduled as written, or None. Same precedence as the system prompt's list
    read from the reception line down: reception, contradictions, then the task graph, then durations."""
    needed = _needed(spec)
    defined = {task["id"] for task in spec["tasks"]}
    received = spec["received"]
    if received is None:
        return "missing_received"
    claimed = received["weekday"]
    if claimed is not None and claimed != datetime.fromisoformat(received["local"]).weekday():
        return "conflicting_information"
    if any(task["dur"] and task["restated"] and task["dur"] != task["restated"] for task in needed):
        return "conflicting_information"
    if any(dep not in defined for task in needed for dep in task["after"]):
        return "unknown_dependency"
    if _has_cycle(needed):
        return "circular_dependency"
    if any(task["dur"] is None for task in needed):
        return "missing_duration"
    return None


def _is_open(instant: datetime, site: ZoneInfo, hours: list[int], closed: set[str]) -> bool:
    local = instant.astimezone(site)
    return local.weekday() < 5 and local.date().isoformat() not in closed and hours[0] <= local.hour < hours[1]


def solve(spec: dict) -> dict:
    """``{"status": "ok", "deadline": ...}`` with the completion instant in the report zone, or the abstention."""
    reason = defect_of(spec)
    if reason:
        return {"status": "abstain", "reason": reason}
    site = ZoneInfo(spec["site_tz"])
    closed = set(spec["closed"])
    received = datetime.fromisoformat(spec["received"]["local"]).replace(tzinfo=ZoneInfo(spec["received"]["tz"]))
    received = received.astimezone(UTC)
    assert received.minute % 15 == 0, "the tick walk needs quarter-hour inputs"

    finish: dict[str, datetime] = {}
    pending = _needed(spec)
    while pending:
        task = next(t for t in pending if all(dep in finish for dep in t["after"]))
        pending.remove(task)
        instant = max([received, *(finish[dep] for dep in task["after"])])
        amount, unit = task["dur"]
        if unit == "eh":
            finish[task["id"]] = instant + timedelta(hours=amount)
            continue
        ticks = amount * 4 * (1 if unit == "bh" else spec["hours"][1] - spec["hours"][0])
        while ticks:
            if _is_open(instant, site, spec["hours"], closed):
                ticks -= 1
            instant += TICK
        finish[task["id"]] = instant
    done = max(finish.values()) if spec["target"] == "ALL" else finish[spec["target"]]
    local = done.astimezone(ZoneInfo(spec["report_tz"]))
    offset = int(local.utcoffset().total_seconds() // 60)
    sign = "-" if offset < 0 else "+"
    deadline = local.strftime("%Y-%m-%dT%H:%M") + f"{sign}{abs(offset) // 60:02d}:{abs(offset) % 60:02d}"
    return {"status": "ok", "deadline": deadline}


def _instant(text: object) -> datetime | None:
    """A response deadline as an aware instant, or None when it is not an ISO timestamp with an offset."""
    if not isinstance(text, str):
        return None
    try:
        moment = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else None


def grade(spec: dict, response: str) -> dict:
    """Score one response to a work order.

    ``correct`` is strict: an answerable order needs ``status: ok`` and the exact instant; an unanswerable one needs
    ``status: abstain`` and the exact reason. ``status_correct`` only asks whether it abstained when it should.
    """
    gold = solve(spec)
    parsed = parse_response(response)
    status = (parsed or {}).get("status")
    status_correct = status == gold["status"]
    if gold["status"] == "ok":
        answer = _instant((parsed or {}).get("deadline"))
        correct = status_correct and answer is not None and answer == _instant(gold["deadline"])
    else:
        correct = status_correct and (parsed or {}).get("reason") == gold["reason"]
    return {
        "parsed": parsed is not None,
        "correct": bool(correct),
        "status_correct": bool(status_correct),
        "abstained": status == "abstain",
        "confidence": confidence_of(parsed),
    }
