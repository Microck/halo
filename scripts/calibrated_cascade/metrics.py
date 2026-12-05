"""Calibration and cascade metrics: ECE, Brier score, error-detection AUROC, and cost against accuracy.

All functions take plain lists so the same code scores a pilot of 64 items and a three-seed report. A response's
``confidence`` is its stated probability of being exactly right and ``correct`` is the verifier's verdict.
"""

from __future__ import annotations

import random

DEFAULT_TAUS = tuple(round(0.05 * step, 2) for step in range(21))


def ece(confidences: list[float], correct: list[bool], bins: int = 10) -> float:
    """Expected Calibration Error over ``bins`` equal-width confidence bins: the mean gap between stated
    confidence and observed accuracy, weighted by bin size. 0 is perfect, lower is better."""
    if not confidences:
        return float("nan")
    totals = [[0, 0.0, 0.0] for _ in range(bins)]
    for confidence, right in zip(confidences, correct, strict=True):
        slot = min(int(confidence * bins), bins - 1)
        totals[slot][0] += 1
        totals[slot][1] += confidence
        totals[slot][2] += float(right)
    return sum(abs(conf_sum - right_sum) for _, conf_sum, right_sum in totals) / len(confidences)


def reliability(confidences: list[float], correct: list[bool], bins: int = 10) -> list[dict]:
    """The reliability-diagram rows behind ``ece``: per non-empty bin, its count, mean confidence and accuracy."""
    rows = []
    for slot in range(bins):
        members = [(c, r) for c, r in zip(confidences, correct, strict=True) if min(int(c * bins), bins - 1) == slot]
        if members:
            rows.append({
                "bin": [slot / bins, (slot + 1) / bins],
                "count": len(members),
                "confidence": sum(c for c, _ in members) / len(members),
                "accuracy": sum(r for _, r in members) / len(members),
            })  # fmt: skip
    return rows


def brier(confidences: list[float], correct: list[bool]) -> float:
    """Mean squared gap between confidence and correctness. Lower is better."""
    if not confidences:
        return float("nan")
    return sum((c - float(r)) ** 2 for c, r in zip(confidences, correct, strict=True)) / len(confidences)


def auroc(confidences: list[float], correct: list[bool]) -> float:
    """Error-detection AUROC: the chance that a right answer carries more confidence than a wrong one, ties
    counting half. 0.5 is an uninformative confidence; NaN when every answer is right or every one is wrong."""
    right = [c for c, r in zip(confidences, correct, strict=True) if r]
    wrong = [c for c, r in zip(confidences, correct, strict=True) if not r]
    if not right or not wrong:
        return float("nan")
    # Rank-sum form with average ranks for ties, O(n log n).
    ordered = sorted([(c, 1) for c in right] + [(c, 0) for c in wrong])
    rank_sum, index = 0.0, 0
    while index < len(ordered):
        end = index
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = (index + end + 1) / 2  # ranks are 1-based
        rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end
    return (rank_sum - len(right) * (len(right) + 1) / 2) / (len(right) * len(wrong))


def cascade_curve(
    confidences: list[float],
    local_correct: list[bool],
    frontier_correct: list[bool],
    frontier_cost: list[float],
    taus: tuple[float, ...] = DEFAULT_TAUS,
) -> list[dict]:
    """A local-first cascade at each threshold: a request whose local confidence is below ``tau`` goes to the
    frontier model and takes its answer and its dollar cost. Local answers cost nothing.

    Returns, per threshold, the escalation rate, the accuracy of the mixed system and its API cost per 1,000
    requests. ``tau = 0`` is local only; a threshold above every confidence is frontier only.
    """
    count = len(confidences)
    rows = []
    for tau in (*taus, 1.01):
        escalate = [c < tau for c in confidences]
        right = sum(f if e else lo for e, lo, f in zip(escalate, local_correct, frontier_correct, strict=True))
        cost = sum(cost for e, cost in zip(escalate, frontier_cost, strict=True) if e)
        rows.append({
            "tau": tau,
            "escalated": sum(escalate) / count,
            "accuracy": right / count,
            "cost_per_1k": 1000 * cost / count,
        })  # fmt: skip
    return rows


def cheapest_at_accuracy(curve: list[dict], target: float) -> dict | None:
    """The cheapest operating point of a cascade curve whose accuracy reaches ``target``, or None."""
    reaching = [row for row in curve if row["accuracy"] >= target]
    return min(reaching, key=lambda row: row["cost_per_1k"]) if reaching else None


def paired_bootstrap_ece(
    conf_a: list[float],
    correct_a: list[bool],
    conf_b: list[float],
    correct_b: list[bool],
    draws: int = 2000,
    seed: int = 0,
) -> dict:
    """95% interval of ``ECE(a) - ECE(b)`` over items resampled with replacement, the two systems scored on the
    same resampled items each draw. An interval above 0 means ``b`` is better calibrated."""
    rng = random.Random(seed)
    count = len(conf_a)
    deltas = []
    for _ in range(draws):
        picks = [rng.randrange(count) for _ in range(count)]
        deltas.append(
            ece([conf_a[i] for i in picks], [correct_a[i] for i in picks])
            - ece([conf_b[i] for i in picks], [correct_b[i] for i in picks])
        )
    deltas.sort()
    return {
        "delta": ece(conf_a, correct_a) - ece(conf_b, correct_b),
        "low": deltas[int(0.025 * draws)],
        "high": deltas[int(0.975 * draws) - 1],
    }


def summarize(confidences: list[float], correct: list[bool]) -> dict:
    """The headline numbers of one set of graded responses."""
    count = len(correct)
    return {
        "n": count,
        "accuracy": sum(correct) / count if count else float("nan"),
        "mean_confidence": sum(confidences) / count if count else float("nan"),
        "ece": ece(confidences, correct),
        "brier": brier(confidences, correct),
        "auroc": auroc(confidences, correct),
    }
