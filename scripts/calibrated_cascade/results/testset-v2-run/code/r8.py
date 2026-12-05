"""R8 (exploratory, post hoc, never a gate): amended G7 with an item-level fee estimate. Ops material, CPU only.

    python r8.py --graded <dir of graded-seed*.jsonl> --front <nebius answers> --items <item files...> \
        --trained <pyes.jsonl> [--draws 2000] --out r8.json

Definition, fixed before the test run (orchestrator Amendment 2):
- n_in(item) = number of tokens of the request text under the base model's tokenizer (mistralai/Ministral-3-8B-
  Instruct-2512-BF16 at fb3313d2). The system prompt is the same for every item, so it adds a constant and is left out.
  This is known before the hosted call.
- fee_hat(item) = a + b * n_in(item), ordinary least squares fitted per task group on the items of the OTHER
  report._half fold (their billed Nebius fees), floored at 10% of that group's mean fee on the other fold.
- Both routers use this fee_hat. Trained router: rule (b), priority (1 - c) / fee_hat, escalate while the summed
  fee_hat stays within budget x (summed fee_hat of the half); its realized spend r is recorded. Group-prior router:
  priority (1 - prior) / fee_hat (prior = the group's local accuracy on the other fold), ties broken by a seeded
  shuffle (200 shuffles), escalating until its realized spend equals r, the crossing item escalated in part.
- R8 = trained accuracy minus group-prior accuracy at that equal realized spend, in points, averaged over the
  budgets 25 / 50 / 75%, the two halves and the three seeds; paired item bootstrap, all seeds kept in each draw.
"""
import argparse, hashlib, json, statistics, sys
import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from scripts.calibrated_cascade import report
from scripts.calibrated_cascade.common import BASE_MODEL, BASE_REVISION, read_jsonl

BUDGETS = (0.25, 0.50, 0.75)
SHUFFLES = 200
ap = argparse.ArgumentParser()
ap.add_argument("--graded", required=True)
ap.add_argument("--front", required=True)
ap.add_argument("--items", nargs="+", required=True)
ap.add_argument("--trained", required=True)
ap.add_argument("--draws", type=int, default=2000)
ap.add_argument("--out", required=True)
args = ap.parse_args()

arm = {s: {i: r for i, r in rows.items() if r["kind"] != "control"} for s, rows in report.load_arm(args.graded).items()}
SEEDS = sorted(arm); IDS = sorted(arm[SEEDS[0]])
right = {(s, i): bool(arm[s][i]["correct"]) for s in SEEDS for i in IDS}
grp = {i: f'{arm[SEEDS[0]][i]["kind"]}/{arm[SEEDS[0]][i]["split"]}' for i in IDS}
GROUPS = sorted(set(grp.values()))
half = {i: report._half(i) for i in IDS}
front = {r["id"]: r for r in read_jsonl(args.front)}
fee = {i: float(front[i]["cost"]) for i in IDS}; hright = {i: bool(front[i]["correct"]) for i in IDS}
conf = {(r["seed"], r["id"]): round(r["p_yes"], 2) for r in read_jsonl(args.trained)}
tok = Tokenizer.from_file(hf_hub_download(BASE_MODEL, "tokenizer.json", revision=BASE_REVISION))
text = {it["id"]: it["text"] for path in args.items for it in read_jsonl(path)}
n_in = {i: len(tok.encode(text[i], add_special_tokens=False).ids) for i in IDS}
tie = {i: int(hashlib.sha256(("tie" + i).encode()).hexdigest(), 16) / 2**256 for i in IDS}

FEE_HAT, FIT = {}, {}
for h in (0, 1):
    for g in GROUPS:
        tr = [i for i in IDS if grp[i] == g and half[i] != h]
        x = np.array([n_in[i] for i in tr], float); y = np.array([fee[i] for i in tr])
        b, a = np.polyfit(x, y, 1)
        floor = 0.1 * y.mean()
        FIT[f"{g}/fit_on_half_{1 - h}"] = {"a": a, "b": b, "floor": floor}
        for i in IDS:
            if grp[i] == g and half[i] == h:
                FEE_HAT[i] = max(a + b * n_in[i], floor)
GP = {}
for s in SEEDS:
    for h in (0, 1):
        for g in GROUPS:
            tr = [i for i in IDS if grp[i] == g and half[i] != h]
            v = sum(right[(s, i)] for i in tr) / len(tr)
            GP.update({(s, i): v for i in IDS if grp[i] == g and half[i] == h})
FULL = {h: [i for i in IDS if half[i] == h] for h in (0, 1)}


def r8(ibh, seed=1):
    rng = np.random.default_rng(seed)
    diffs = {b: [] for b in BUDGETS}; spends = {b: [] for b in BUDGETS}
    for s in SEEDS:
        for h in (0, 1):
            test = ibh[h]; n = len(test)
            fees = np.array([fee[i] for i in test]); fh = np.array([FEE_HAT[i] for i in test])
            local = np.array([right[(s, i)] for i in test], float)
            gain = np.array([hright[i] for i in test], float) - local
            order = sorted(range(n), key=lambda k: (-(1 - conf[(s, test[k])]) / fh[k], tie[test[k]]))
            gp_key = np.array([-(1 - GP[(s, i)]) for i in test]) / fh
            perms = np.array([np.lexsort((rng.random(n), gp_key)) for _ in range(SHUFFLES)])
            fee_sorted = fees[perms]; gain_sorted = gain[perms]
            cum = np.cumsum(fee_sorted, axis=1)
            cum_gain = np.concatenate([np.zeros((SHUFFLES, 1)), np.cumsum(gain_sorted, axis=1)], axis=1)
            rows = np.arange(SHUFFLES)
            for b in BUDGETS:
                escalated, est = [], 0.0
                for k in order:
                    if est + fh[k] > b * fh.sum():
                        break
                    est += fh[k]; escalated.append(k)
                r = fees[escalated].sum()
                acc_t = (local.sum() + gain[escalated].sum()) / n
                full = (cum <= r + 1e-12).sum(axis=1)
                before = np.where(full > 0, cum[rows, np.maximum(full - 1, 0)], 0.0)
                nxt = np.minimum(full, n - 1)
                frac = np.where(full < n, (r - before) / fee_sorted[rows, nxt], 0.0)
                g_gain = cum_gain[rows, full] + frac * np.where(full < n, gain_sorted[rows, nxt], 0.0)
                diffs[b].append(acc_t - float(((local.sum() + g_gain) / n).mean())); spends[b].append(r / fees.sum())
    per = {str(b): {"trained_minus_gp": 100 * statistics.fmean(diffs[b]), "realized_spend": statistics.fmean(spends[b])} for b in BUDGETS}
    return statistics.fmean(v["trained_minus_gp"] for v in per.values()), per


point, per = r8(FULL)
rng = np.random.default_rng(0)
draws = sorted(r8({h: [v[k] for k in rng.integers(0, len(v), len(v))] for h, v in FULL.items()})[0] for _ in range(args.draws))
ci = (draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1])
r2 = {}
for g in GROUPS:
    ids = [i for i in IDS if grp[i] == g]
    y = np.array([fee[i] for i in ids]); p = np.array([FEE_HAT[i] for i in ids])
    r2[g] = float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
out = {"r8_trained_minus_gp": point, "ci": ci, "per_budget": per, "fee_hat_r2_cross_fitted": r2, "fits": FIT, "draws": args.draws}
json.dump(out, open(args.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("r8_trained_minus_gp", "ci", "per_budget", "fee_hat_r2_cross_fitted")}, indent=1))
