"""Gate numbers for check-turn confidences on a panel (dev or test). Ops material, CPU only.

    python devscore.py --graded <dir with graded-seed*.jsonl of Pass 1> --front <nebius hosted answers> \
        --trained <pyes.jsonl> --reader base=<pyes.jsonl> --reader stage1=<pyes.jsonl> [--draws 2000] --out x.json

Confidences are P(yes) rounded to two decimals, as the final response states them. Per gates-v2.md (frozen):
- ECE (10 bins), Brier, AUROC: per seed over the task items, then the mean of the three seeds.
- G5b: AUROC(trained) - AUROC(stronger untrained reader), paired item bootstrap, all seeds kept in each draw.
- G7 (Amendment 1, Dec 5 02:12 UTC): the trained router runs rule (b) (1 - c) / fee_hat until its ESTIMATED spend
  reaches the budget (25/50/75% of always-hosted fees, fee_hat = per-group mean fee on the other report._half fold);
  its realized spend r is recorded. The group-prior router escalates in its own priority order (groups by
  (1 - prior) / fee_hat, a seeded shuffle inside a group, 200 shuffles) until its realized spend equals r; the item
  that crosses r is escalated in part (its fraction of the fee, the same fraction of its accuracy change), so the
  two spends are equal exactly instead of the group prior stopping one item short. G7 = trained accuracy minus that
  group-prior accuracy, averaged over budgets, halves and seeds; paired item bootstrap.
  Reported ungated: the first-frozen comparison at equal estimated spend (with each router's realized spend) and
  both routers against random routing at their own realized spend.
"""
import argparse, hashlib, json, random, statistics, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from scripts.calibrated_cascade import metrics, report
from scripts.calibrated_cascade.common import read_jsonl

BUDGETS = (0.25, 0.50, 0.75)
ap = argparse.ArgumentParser()
ap.add_argument("--graded", required=True)
ap.add_argument("--front", required=True)
ap.add_argument("--trained", required=True)
ap.add_argument("--reader", action="append", default=[])
ap.add_argument("--draws", type=int, default=2000)
ap.add_argument("--out", required=True)
args = ap.parse_args()

arm = {s: {i: r for i, r in rows.items() if r["kind"] != "control"} for s, rows in report.load_arm(args.graded).items()}
SEEDS = sorted(arm); IDS = sorted(arm[SEEDS[0]])
right = {(s, i): bool(arm[s][i]["correct"]) for s in SEEDS for i in IDS}
grp = {i: f'{arm[SEEDS[0]][i]["kind"]}/{arm[SEEDS[0]][i]["split"]}' for i in IDS}
GROUPS = sorted(set(grp.values()))
half = {i: report._half(i) for i in IDS}
tie = {i: int(hashlib.sha256(("tie" + i).encode()).hexdigest(), 16) / 2**256 for i in IDS}
front = {r["id"]: r for r in read_jsonl(args.front)}
fee = {i: float(front[i]["cost"]) for i in IDS}; hright = {i: bool(front[i]["correct"]) for i in IDS}


def load(path):
    rows = {(r["seed"], r["id"]): round(r["p_yes"], 2) for r in read_jsonl(path)}
    missing = [k for k in right if k not in rows]
    assert not missing, f"{path}: {len(missing)} missing, e.g. {missing[:2]}"
    return rows


def headline(conf, ids=IDS):
    per = [metrics.summarize([conf[(s, i)] for i in ids], [right[(s, i)] for i in ids]) for s in SEEDS]
    return {k: statistics.fmean(p[k] for p in per) for k in ("accuracy", "mean_confidence", "ece", "brier", "auroc")}


def auroc_ids(conf, ids):
    return statistics.fmean(metrics.auroc([conf[(s, i)] for i in ids], [right[(s, i)] for i in ids]) for s in SEEDS)


def group_prior():
    out = {}
    for s in SEEDS:
        for h in (0, 1):
            for g in GROUPS:
                tr = [i for i in IDS if grp[i] == g and half[i] != h]
                v = sum(right[(s, i)] for i in tr) / len(tr)
                out.update({(s, i): v for i in IDS if grp[i] == g and half[i] == h})
    return out


FEE_HAT = {h: {g: statistics.fmean(fee[i] for i in IDS if grp[i] == g and half[i] != h) for g in GROUPS} for h in (0, 1)}


def route(conf, ibh):
    """Per budget: cascade accuracy and random accuracy at the realized spend, averaged over seeds and halves."""
    casc = {b: [] for b in BUDGETS}; rand = {b: [] for b in BUDGETS}; spend = {b: [] for b in BUDGETS}
    for s in SEEDS:
        for h in (0, 1):
            test = ibh[h]; fh = FEE_HAT[h]; n = len(test)
            order = sorted(range(n), key=lambda k: (-(1 - conf[(s, test[k])]) / fh[grp[test[k]]], tie[test[k]]))
            est_total = sum(fh[grp[i]] for i in test); total = sum(fee[i] for i in test)
            local = sum(right[(s, i)] for i in test) / n; host = sum(hright[i] for i in test) / n
            for b in BUDGETS:
                escalated, est = set(), 0.0
                for k in order:
                    c = fh[grp[test[k]]]
                    if est + c > b * est_total:
                        break
                    est += c; escalated.add(k)
                acc = sum(hright[test[k]] if k in escalated else right[(s, test[k])] for k in range(n)) / n
                q = sum(fee[test[k]] for k in escalated) / total
                casc[b].append(acc); rand[b].append(q * host + (1 - q) * local); spend[b].append(q)
    m = lambda d: {b: statistics.fmean(v) for b, v in d.items()}
    return m(casc), m(rand), m(spend)


SHUFFLES = 200


def equal_spend(conf, gp, ibh, seed):
    """Amended G7 per budget: trained accuracy, its realized spend, and the group prior's accuracy at that spend."""
    rng = np.random.default_rng(seed)
    acc_t = {b: [] for b in BUDGETS}; acc_g = {b: [] for b in BUDGETS}; spent = {b: [] for b in BUDGETS}
    for s in SEEDS:
        for h in (0, 1):
            test = ibh[h]; fh = FEE_HAT[h]; n = len(test)
            fees = np.array([fee[i] for i in test]); total = fees.sum()
            local = np.array([right[(s, i)] for i in test], dtype=float)
            gain = np.array([hright[i] for i in test], dtype=float) - local
            order = sorted(range(n), key=lambda k: (-(1 - conf[(s, test[k])]) / fh[grp[test[k]]], tie[test[k]]))
            est_total = sum(fh[grp[i]] for i in test)
            # The group prior's priority is one value per group: rank groups by it, shuffle inside each group.
            ratio = {g: -(1 - gp[(s, next(i for i in test if grp[i] == g))]) / fh[g] for g in GROUPS if any(grp[i] == g for i in test)}
            rank = {g: k for k, g in enumerate(sorted(ratio, key=lambda g: (ratio[g], g)))}
            group_rank = np.array([rank[grp[i]] for i in test], dtype=float)
            perms = np.argsort(group_rank[None, :] * 2 + rng.random((SHUFFLES, n)), axis=1)
            fee_sorted = fees[perms]; gain_sorted = gain[perms]
            cum = np.cumsum(fee_sorted, axis=1)
            cum_gain = np.concatenate([np.zeros((SHUFFLES, 1)), np.cumsum(gain_sorted, axis=1)], axis=1)
            rows = np.arange(SHUFFLES)
            for b in BUDGETS:
                escalated, est = [], 0.0
                for k in order:
                    c = fh[grp[test[k]]]
                    if est + c > b * est_total:
                        break
                    est += c; escalated.append(k)
                r = fees[escalated].sum()
                acc_t[b].append((local.sum() + gain[escalated].sum()) / n); spent[b].append(r / total)
                full = (cum <= r + 1e-12).sum(axis=1)  # items escalated whole in each shuffle
                before = np.where(full > 0, cum[rows, np.maximum(full - 1, 0)], 0.0)
                nxt = np.minimum(full, n - 1)
                frac = np.where(full < n, (r - before) / fee_sorted[rows, nxt], 0.0)
                g_gain = cum_gain[rows, full] + frac * np.where(full < n, gain_sorted[rows, nxt], 0.0)
                acc_g[b].append(float(((local.sum() + g_gain) / n).mean()))
    m = lambda d: {b: statistics.fmean(v) for b, v in d.items()}
    return m(acc_t), m(spent), m(acc_g)


def g7_numbers(conf, gp, ibh):
    c, r, _ = route(conf, ibh); cg, rg, _ = route(gp, ibh)
    vs_gp = statistics.fmean(100 * (c[b] - cg[b]) for b in BUDGETS)
    at, _, ag = equal_spend(conf, gp, ibh, seed=1)
    amended = statistics.fmean(100 * (at[b] - ag[b]) for b in BUDGETS)
    return vs_gp, statistics.fmean(100 * (c[b] - r[b]) for b in BUDGETS), statistics.fmean(100 * (cg[b] - rg[b]) for b in BUDGETS), amended


trained = load(args.trained)
readers = {name: load(path) for name, path in (x.split("=", 1) for x in args.reader)}
out = {"trained": headline(trained), "readers": {n: headline(c) for n, c in readers.items()},
       "groups": {g: {"trained": headline(trained, [i for i in IDS if grp[i] == g]),
                      **{n: headline(c, [i for i in IDS if grp[i] == g]) for n, c in readers.items()}} for g in GROUPS}}
stronger = max(readers, key=lambda n: out["readers"][n]["auroc"]) if readers else None
out["stronger_reader"] = stronger
gp = group_prior()
full = {h: [i for i in IDS if half[i] == h] for h in (0, 1)}
c, r, sp = route(trained, full); cg, rg, spg = route(gp, full)
out["g7"] = {"per_budget": {str(b): {"first_frozen_trained_minus_gp": 100 * (c[b] - cg[b]), "trained_minus_random": 100 * (c[b] - r[b]),
                                     "gp_minus_random": 100 * (cg[b] - rg[b]), "spend_trained": sp[b], "spend_gp": spg[b],
                                     "acc_trained": c[b], "acc_gp": cg[b]} for b in BUDGETS}}
point = g7_numbers(trained, gp, full)
out["g7"].update(first_frozen_trained_minus_gp=point[0], trained_minus_random=point[1], gp_minus_random=point[2],
                 amended_trained_minus_gp=point[3])
at, rs, ag = equal_spend(trained, gp, full, seed=1)
for b in BUDGETS:
    out["g7"]["per_budget"][str(b)].update(amended_spend=rs[b], amended_acc_trained=at[b], amended_acc_gp=ag[b],
                                           amended_trained_minus_gp=100 * (at[b] - ag[b]))

rng = random.Random(0)
draws_g5, draws_g7 = [], []
for _ in range(args.draws):
    sample = [IDS[rng.randrange(len(IDS))] for _ in IDS]
    if stronger:
        draws_g5.append(auroc_ids(trained, sample) - auroc_ids(readers[stronger], sample))
    ibh = {h: [v[rng.randrange(len(v))] for _ in v] for h, v in full.items()}
    draws_g7.append(g7_numbers(trained, gp, ibh))
ci = lambda v: (sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v)) - 1])
if stronger:
    out["g5b"] = {"diff": out["trained"]["auroc"] - out["readers"][stronger]["auroc"], "ci": ci(draws_g5)}
for k, name in enumerate(("first_frozen_trained_minus_gp", "trained_minus_random", "gp_minus_random", "amended_trained_minus_gp")):
    out["g7"][name + "_ci"] = ci([d[k] for d in draws_g7])
json.dump(out, open(args.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("trained", "readers", "stronger_reader", "g5b", "g7") if k in out}, indent=1))
for g in GROUPS:
    print(g, {n: (round(v["auroc"], 3), round(v["ece"], 3), round(v["mean_confidence"], 3)) for n, v in out["groups"][g].items()})
