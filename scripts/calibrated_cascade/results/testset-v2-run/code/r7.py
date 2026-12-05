"""R7 on a panel: report.cascade unchanged, with the check-turn confidence (P(yes) rounded to 2 decimals)
replacing the stated confidence of the shared Pass 1 arm. Ops material, CPU only.

    python r7.py <graded dir> <pyes.jsonl> <frontier dir with frontier_{nebius,mistral}_<panel>.jsonl> <panel>
"""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from scripts.calibrated_cascade import report
from scripts.calibrated_cascade.common import read_jsonl

graded, pyes, fdir, panel = sys.argv[1:5]
orig_half = report._half
report._half = lambda i: orig_half(i.split("#")[0])  # bootstrap copies keep their item's fold
conf = {(r["seed"], r["id"]): round(r["p_yes"], 2) for r in read_jsonl(pyes)}
arm = {s: {i: {**r, "confidence": conf[(s, i)]} for i, r in rows.items() if r["kind"] != "control"}
       for s, rows in report.load_arm(graded).items()}
ids = sorted(arm[min(arm)])
import os  # a provider with no answer file is skipped (Mistral on test: not measured, gates-v2 Amendment 3)
front = {h: {r["id"]: r for r in read_jsonl(f"{fdir}/frontier_{h}_{panel}.jsonl")} for h in ("nebius", "mistral")
         if os.path.exists(f"{fdir}/frontier_{h}_{panel}.jsonl")}
oracle = {s: {i: {**r, "confidence": 1.0 if r["correct"] else 0.0} for i, r in rows.items()} for s, rows in arm.items()}


def boot(a, host, draws=300, seed=0):
    rng = random.Random(seed); out = []
    for _ in range(draws):
        pick = [ids[rng.randrange(len(ids))] for _ in ids]
        sub = {s: {f"{i}#{k}": rows[i] for k, i in enumerate(pick)} for s, rows in a.items()}
        fr = {f"{i}#{k}": front[host][i] for k, i in enumerate(pick)}
        out.append(report.cascade(sub, fr, "task")["operating"]["matched"]["saving"])
    out.sort(); return out[int(0.025 * draws)], out[int(0.975 * draws) - 1]


for name, a in (("check adapter", arm), ("perfect router", oracle)):
    for h in front:
        m = report.cascade(a, front[h], "task")["operating"]["matched"]
        lo, hi = boot(a, h)
        print(f"{name} | {h} | saving {100*m['saving']:.1f}% [{100*lo:.1f}, {100*hi:.1f}] | escalated {m['escalated']:.2f} "
              f"| accuracy {m['accuracy']:.3f} vs hosted {m['hosted_accuracy']:.3f}", flush=True)
