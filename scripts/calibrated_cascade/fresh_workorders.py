"""Independent fresh work-order generator: a second held-out set that shares no code path with ``workorders.py``.

Written separately on purpose. It has its own sampler (random layered task graphs, laboratory requests, year
2028), its own English and French wording and its own renderer, and it takes every label from the tick-walk
solver in ``verifier.py`` instead of the main generator's calendar arithmetic. Only the spec schema and the
task rules of the system prompt are shared, so a model that learned the training generator's surface forms gets
no help here.

    python -m scripts.calibrated_cascade.fresh_workorders --count 200 --seed 9001 --out data/fresh_orders.jsonl
"""

from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from scripts.calibrated_cascade import verifier
from scripts.calibrated_cascade.common import write_jsonl

YEAR = 2028
PLACES = ("America/New_York", "Europe/Paris", "UTC")
SHIFTS = ((9, 17), (8, 17), (10, 19), (7, 16))
# Offset changes of 2028: New York on 12 March and 5 November, Paris on 26 March and 29 October.
CLOCK_CHANGES = {
    "America/New_York": ((3, 12), (11, 5)),
    "Europe/Paris": ((3, 26), (10, 29)),
}

JOBS = [
    ("sterilise the fermenter", "stériliser le fermenteur"),
    ("align the laser bench", "aligner le banc laser"),
    ("restock the reagent cabinet", "réapprovisionner l'armoire à réactifs"),
    ("service the centrifuge", "réviser la centrifugeuse"),
    ("map the freezer temperatures", "cartographier les températures du congélateur"),
    ("validate the pipetting robot", "valider le robot de pipetage"),
    ("archive the raw spectra", "archiver les spectres bruts"),
    ("replace the fume hood filter", "remplacer le filtre de la hotte"),
    ("brief the night technicians", "informer les techniciens de nuit"),
]
RUNS = [
    ("incubation run", "cycle d'incubation"),
    ("overnight sequencing run", "séquençage en continu"),
    ("vacuum pump-down", "mise sous vide"),
]

TEXT = {
    "en": {
        "zone": {"America/New_York": "New York time", "Europe/Paris": "Paris time", "UTC": "UTC"},
        "days": ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"),
        "bh": "{n} h of business time",
        "bd": "{n} full business day(s)",
        "eh": "{n} h of continuous run time (elapsed, day and night)",
        "none": "length unknown",
        "and": " and ",
    },
    "fr": {
        "zone": {"America/New_York": "heure de New York", "Europe/Paris": "heure de Paris", "UTC": "UTC"},
        "days": ("lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."),
        "bh": "{n} h de temps ouvré",
        "bd": "{n} journée(s) ouvrée(s) complète(s)",
        "eh": "{n} h de fonctionnement continu (temps écoulé, jour et nuit)",
        "none": "durée inconnue",
        "and": " et ",
    },
}


def _length(dur: list | None, words: dict) -> str:
    return words[dur[1]].format(n=dur[0]) if dur else words["none"]


def _stamp(received: dict, words: dict) -> str:
    moment = datetime.fromisoformat(received["local"])
    day = f"{words['days'][received['weekday']]} " if received["weekday"] is not None else ""
    return f"{day}{moment:%Y-%m-%d %H:%M}"


def _form(spec: dict) -> str:
    """Form layout: labeled fields, one job per line."""
    fr = spec["lang"] == "fr"
    words = TEXT[spec["lang"]]
    zone = words["zone"]
    out = ["DEMANDE D'INTERVENTION LABORATOIRE" if fr else "LAB SERVICE REQUEST"]
    if spec["received"] is None:
        out.append("Déposée : champ laissé vide" if fr else "Filed: field left empty")
    else:
        filed = "Déposée" if fr else "Filed"
        out.append(f"{filed}: {_stamp(spec['received'], words)} [{zone[spec['received']['tz']]}]")
    opening = f"{spec['hours'][0]:02d}:00-{spec['hours'][1]:02d}:00"
    if fr:
        out.append(f"Laboratoire en {zone[spec['site_tz']]}, ouvert {opening} du lundi au vendredi")
    else:
        out.append(f"Lab runs on {zone[spec['site_tz']]}, staffed {opening} Monday-Friday")
    if spec["closed"]:
        out.append(("Jours sans personnel : " if fr else "Unstaffed dates: ") + ", ".join(spec["closed"]))
    for task in spec["tasks"]:
        line = f"  {task['id']}. {task['label']} / {_length(task['dur'], words)}"
        if task["after"]:
            line += (" / prérequis : " if fr else " / prerequisites: ") + ", ".join(task["after"])
        out.append(line)
        if task["restated"]:
            also = "autre mention pour" if fr else "also listed for"
            out.append(f"  ({also} {task['id']}: {_length(task['restated'], words)})")
    report = zone[spec["report_tz"]]
    if spec["target"] == "ALL":
        out.append(f"À fournir : fin de toute la demande, en {report}" if fr else
                   f"Wanted: end of the entire request, in {report}")  # fmt: skip
    else:
        out.append(f"À fournir : fin du point {spec['target']}, en {report}" if fr else
                   f"Wanted: end of item {spec['target']}, in {report}")  # fmt: skip
    return "\n".join(out)


def _letter(spec: dict) -> str:
    """Letter layout: running sentences, the question first."""
    fr = spec["lang"] == "fr"
    words = TEXT[spec["lang"]]
    zone = words["zone"]
    report = zone[spec["report_tz"]]
    what = ("l'ensemble de la demande" if fr else "the entire request") if spec["target"] == "ALL" else (
        f"le point {spec['target']}" if fr else f"item {spec['target']}")  # fmt: skip
    out = [f"Pouvez-vous me dire quand {what} sera terminé, en {report} ?" if fr else
           f"Could you tell me when {what} will be finished, in {report}?"]  # fmt: skip
    if spec["received"] is None:
        out.append(
            "Le dépôt de la demande n'a pas été horodaté."
            if fr
            else "The filing of the request was never timestamped."
        )
    else:
        stamp, tz = _stamp(spec["received"], words), zone[spec["received"]["tz"]]
        out.append(
            f"La demande a été déposée le {stamp} ({tz})." if fr else f"The request was filed on {stamp} ({tz})."
        )
    opening = f"{spec['hours'][0]:02d}:00", f"{spec['hours'][1]:02d}:00"
    site = zone[spec["site_tz"]]
    out.append(f"Le laboratoire vit en {site} et il est occupé de {opening[0]} à {opening[1]}, du lundi au vendredi."
               if fr else
               f"The lab lives on {site} and is staffed from {opening[0]} to {opening[1]}, Monday to Friday.")  # fmt: skip
    if spec["closed"]:
        dates = words["and"].join(spec["closed"])
        out.append(f"Personne n'y travaille le {dates}." if fr else f"Nobody works there on {dates}.")
    for task in spec["tasks"]:
        length = _length(task["dur"], words)
        sentence = f"Le point {task['id']} ({task['label']}) : {length}" if fr else (
            f"Item {task['id']} ({task['label']}): {length}")  # fmt: skip
        if task["after"]:
            deps = words["and"].join(task["after"])
            sentence += f", à lancer après {deps}" if fr else f", to be launched after {deps}"
        out.append(sentence + ".")
        if task["restated"]:
            length = _length(task["restated"], words)
            out.append(f"Le devis mentionne aussi {length} pour {task['id']}." if fr else
                       f"The quote also mentions {length} for {task['id']}.")  # fmt: skip
    return " ".join(out)


def _layered_graph(rng: random.Random) -> list[list[int]]:
    """A random layered DAG: 2 to 4 layers of 1 to 2 jobs, each job drawing 1 to 2 parents from the layer above."""
    layers, graph = [], []
    for depth in range(rng.randint(2, 4)):
        layer = []
        for _ in range(rng.randint(1, 2)):
            parents = sorted(rng.sample(layers[-1], rng.randint(1, len(layers[-1])))) if depth else []
            layer.append(len(graph))
            graph.append(parents)
        layers.append(layer)
    return graph


def _filing_moment(rng: random.Random, zones: set[str]) -> datetime:
    """Half of the requests are filed in the week before a clock change of one of their zones."""
    changing = sorted(zones - {"UTC"})
    if changing and rng.random() < 0.5:
        month, day = rng.choice(CLOCK_CHANGES[rng.choice(changing)])
        start = datetime(YEAR, month, day) - timedelta(days=rng.randint(0, 6))
    else:
        start = datetime(YEAR, 1, 10) + timedelta(days=rng.randrange(330))
    return start.replace(hour=rng.randrange(6, 22), minute=rng.choice((0, 15, 30, 45)))


def _ancestors(tasks: list[dict], target: str) -> set[str]:
    by_id = {task["id"]: task for task in tasks}
    found: set[str] = set()
    todo = [target]
    while todo:
        current = todo.pop()
        if current in found or current not in by_id:
            continue
        found.add(current)
        todo.extend(by_id[current]["after"])
    return found


def _break(spec: dict, rng: random.Random, relevant: bool) -> None:
    """Damage the request. ``relevant`` damage hits what the answer depends on, the other kind leaves it answerable."""
    ids = [task["id"] for task in spec["tasks"]]
    needed = set(ids) if spec["target"] == "ALL" else _ancestors(spec["tasks"], spec["target"])
    pool = [task for task in spec["tasks"] if (task["id"] in needed) == relevant]
    if not pool:
        return
    task = rng.choice(pool)
    ghost = f"K{len(ids) + 4}"
    if not relevant:
        if rng.random() < 0.5:
            task["dur"] = None
        else:
            task["after"] = [*task["after"], ghost]
        spec["decoy"] = True
        return
    kind = rng.choice(("no_length", "no_filing", "ghost", "loop", "two_lengths", "wrong_day"))
    if kind == "no_length":
        task["dur"] = None
    elif kind == "no_filing":
        spec["received"] = None
    elif kind == "ghost":
        task["after"] = [*task["after"], ghost]
    elif kind == "loop":
        # The task and one of its own ancestors (or itself, for a root) now wait for each other.
        upstream = sorted(_ancestors(spec["tasks"], task["id"]) - {task["id"]}) or [task["id"]]
        root = next(t for t in spec["tasks"] if t["id"] == upstream[0])
        root["after"] = [*root["after"], task["id"]]
    elif kind == "two_lengths":
        task["restated"] = [task["dur"][0] + rng.randint(1, 4), task["dur"][1]]
    else:
        true_day = datetime.fromisoformat(spec["received"]["local"]).weekday()
        spec["received"]["weekday"] = (true_day + rng.randint(1, 6)) % 7


def make_request(rng: random.Random, index: int) -> dict:
    lang = ("en", "fr")[index % 2]
    graph = _layered_graph(rng)
    ids = [f"K{i + 1}" for i in range(len(graph))]
    run_at = rng.randrange(len(graph)) if rng.random() < 0.4 else None
    jobs = rng.sample(JOBS, len(graph))
    tasks = []
    for i, parents in enumerate(graph):
        if i == run_at:
            label, dur = rng.choice(RUNS), [rng.choice((8, 16, 20, 40, 44, 66)), "eh"]
        elif rng.random() < 0.55:
            label, dur = jobs[i], [rng.randint(2, 14), "bh"]
        else:
            label, dur = jobs[i], [rng.randint(1, 4), "bd"]
        tasks.append({"id": ids[i], "label": label[lang == "fr"], "dur": dur, "after": [ids[p] for p in parents],
                      "restated": None})  # fmt: skip
    filed_tz, site_tz, report_tz = (rng.choice(PLACES) for _ in range(3))
    filed = _filing_moment(rng, {filed_tz, site_tz, report_tz})
    site_date = filed.replace(tzinfo=ZoneInfo(filed_tz)).astimezone(ZoneInfo(site_tz)).date()
    candidates = [site_date + timedelta(days=n) for n in range(1, 8)]
    closed = sorted(d.isoformat() for d in candidates if d.weekday() < 5 and rng.random() < 0.12)
    spec = {
        "id": f"wo-fresh-{index:05d}",
        "split": "fresh",
        "family": "fresh",
        "lang": lang,
        "grammar": rng.choice(("fresh_form", "fresh_letter")),
        "topology": "layered",
        "received": {"local": filed.isoformat(timespec="minutes"), "tz": filed_tz,
                     "weekday": filed.weekday() if rng.random() < 0.5 else None},
        "site_tz": site_tz,
        "report_tz": report_tz,
        "hours": list(rng.choice(SHIFTS)),
        "closed": closed,
        "tasks": tasks,
        "target": "ALL" if rng.random() < 0.45 else rng.choice(ids[len(ids) // 2 :]),
        "defect": None,
        "decoy": False,
    }  # fmt: skip
    if rng.random() < 0.25:
        rng.shuffle(spec["tasks"])
    roll = rng.random()
    if roll < 0.2:
        _break(spec, rng, relevant=True)
    elif roll < 0.35:
        _break(spec, rng, relevant=False)
    spec["defect"] = verifier.defect_of(spec)
    return spec


def generate(count: int, seed: int) -> list[dict]:
    """``count`` fresh items; the same arguments always give the same items."""
    rng = random.Random(f"fresh-workorders-{seed}")
    items, texts = [], set()
    while len(items) < count:
        spec = make_request(rng, len(items))
        text = _form(spec) if spec["grammar"] == "fresh_form" else _letter(spec)
        if text in texts:
            continue
        texts.add(text)
        items.append({"id": spec["id"], "kind": "workorder", "lang": spec["lang"], "split": "fresh", "spec": spec,
                      "text": text, "gold": verifier.solve(spec), "trace": ""})  # fmt: skip
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    write_jsonl(args.out, generate(args.count, args.seed))


if __name__ == "__main__":
    main()
