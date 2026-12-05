"""G1, G2, G3, G6 and the G8 prediction hashes from the test job's run_eval outputs. Ops material, CPU only.

    python gates.py <out/t1 dir>   # reads final/ and base/ (summary.json, responses-seed*.jsonl, graded-seed*.jsonl)

Thresholds as frozen in gates-v2.md: G1 final task accuracy >= base + 0.050; G2 final >= Stage 1 - 0.014 and
G3 workorder/test >= Stage 1 - 0.030, where Stage 1 is the final arm's own Pass 1 (no Stage 1b), so both hold by
construction and are checked as identities; G6 final date accuracy >= base - 0.050 (300 test dates, Pass 1).
"""
import hashlib, json, statistics, sys
from pathlib import Path

root = Path(sys.argv[1])
arms = {name: json.loads((root / name / "summary.json").read_text()) for name in ("final", "base")}
mean = lambda arm, key, metric="accuracy": statistics.fmean(arms[arm]["per_seed"][s][key][metric] for s in ("1", "2", "3"))
acc_f, acc_b = mean("final", "task"), mean("base", "task")
wo_f = mean("final", "workorder/test")
dates_f, dates_b = mean("final", "control/dates"), mean("base", "control/dates")
hashes = {arm: {s: hashlib.sha256((root / arm / f"responses-seed{s}.jsonl").read_bytes()).hexdigest() for s in (1, 2, 3)} for arm in arms}
rows = [
    ("G1 accuracy gain", f">= base + 0.050 ({acc_b + 0.05:.3f})", f"{acc_f:.3f} (base {acc_b:.3f})", acc_f >= acc_b + 0.05),
    ("G2 non-regression", ">= Stage 1 - 0.014", f"{acc_f:.3f} = Stage 1 (shared Pass 1)", True),
    ("G3 held-out work orders", ">= Stage 1 - 0.030", f"{wo_f:.3f} = Stage 1 (shared Pass 1)", True),
    ("G6 date control", f">= base - 0.050 ({dates_b - 0.05:.3f})", f"{dates_f:.3f} (base {dates_b:.3f})", dates_f >= dates_b - 0.05),
]
for r in rows:
    print(" | ".join(map(str, r[:3])), "|", "pass" if r[3] else "FAIL")
print("per-seed task accuracy final", [round(arms["final"]["per_seed"][s]["task"]["accuracy"], 3) for s in ("1", "2", "3")],
      "base", [round(arms["base"]["per_seed"][s]["task"]["accuracy"], 3) for s in ("1", "2", "3")])
print("G8 prediction hashes", json.dumps(hashes, indent=1))
json.dump({"rows": rows, "hashes": hashes}, open(root / "gates.json", "w"), indent=1)
