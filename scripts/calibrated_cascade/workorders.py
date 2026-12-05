"""Deterministic EN/FR service work orders with exact completion deadlines.

Each order is a canonical spec (reception timestamp and zone, site zone and business hours, closed days, a task
graph with durations, the task asked about) rendered as English or French text. The label is computed here by
calendar arithmetic and recomputed by ``verifier.py``, which steps through time instead; the CPU tests require the
two to agree on every item. About 20% of orders cannot be scheduled as written and are labeled with the reason to
abstain; some answerable orders carry the same kind of gap in a task the answer does not depend on.

Splits never share a structure. ``sft`` trains Stage 1, ``cal`` feeds Stage 2 and ``dev`` the pilots; half of
``cal``/``dev`` comes from families Stage 1 never saw, so the confidence is fitted under a family shift. ``test``
holds its own task graphs, phrasing grammars, task vocabulary, zone triples and year (2027, so its DST dates are
other dates). ``fresh_workorders.py`` is a separately written generator for a second held-out set.

``check`` feeds the check adapter (``check.py``). Its two families are new to every model: their own task graphs
(6 and 7 tasks, the size of the test graphs), their own phrasing grammars and the year 2028. They reuse the shift
family's zone triples and the training vocabulary, and nothing of ``test``, so the check adapter learns how often
Stage 1 is right on structures it never trained on without seeing a test structure.

    python -m scripts.calibrated_cascade.workorders --split test --count 200 --seed 1 --out data/test_orders.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import random
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from scripts.calibrated_cascade.common import write_jsonl

ZONES = ("America/New_York", "Europe/Paris", "UTC")
UNITS = ("bh", "bd", "eh")  # business hours, business days, elapsed hours

# (reception zone, site zone, report zone). Buckets by position keep every zone in every split while no triple is
# shared: 15 for sft, 3 for the cal/dev shift, 9 for test.
_TRIPLES = list(itertools.product(ZONES, repeat=3))
ZONE_TRIPLES = {
    "sft": [t for i, t in enumerate(_TRIPLES) if i % 9 in (0, 3, 4, 6, 7)],
    "shift": [t for i, t in enumerate(_TRIPLES) if i % 9 == 1],
    "test": [t for i, t in enumerate(_TRIPLES) if i % 9 in (2, 5, 8)],
}
ZONE_TRIPLES["check_a"] = ZONE_TRIPLES["check_b"] = ZONE_TRIPLES["shift"]

FAMILIES = {
    "sft": {
        "year": 2026,
        "topologies": ("chain", "fan_in", "diamond", "tree"),
        "grammars": ("ticket", "memo", "ledger", "narrative"),
        "hours": ((9, 17), (8, 16), (8, 18), (10, 18)),
        "vocab": "train",
    },
    "shift": {
        "year": 2026,
        "topologies": ("merge",),
        "grammars": ("chat",),
        "hours": ((9, 17), (8, 16), (8, 18), (10, 18)),
        "vocab": "train",
    },
    "test": {
        "year": 2027,
        "topologies": ("ladder", "wide_join", "double_diamond"),
        "grammars": ("bulletin", "dispatch"),
        "hours": ((9, 17), (7, 15), (9, 18), (8, 16)),
        "vocab": "test",
    },
    "check_a": {
        "year": 2028,
        "topologies": ("zigzag",),
        "grammars": ("intake",),
        "hours": ((9, 17), (8, 16), (8, 18), (10, 18)),
        "vocab": "train",
    },
    "check_b": {
        "year": 2028,
        "topologies": ("split_join",),
        "grammars": ("voicemail",),
        "hours": ((9, 17), (8, 16), (8, 18), (10, 18)),
        "vocab": "train",
    },
}
# Which families a split draws from.
SPLIT_FAMILIES = {"sft": ("sft",), "cal": ("sft", "shift"), "dev": ("sft", "shift"), "test": ("test",),
                  "check": ("check_a", "check_b")}  # fmt: skip

# (English, French) task labels. Elapsed-time tasks get labels that make sense around the clock.
VOCAB = {
    "train": {
        "work": [
            ("replace the cooling fan", "remplacer le ventilateur"),
            ("reimage the workstation", "réinstaller le poste de travail"),
            ("calibrate the sensor array", "étalonner les capteurs"),
            ("migrate the mailbox", "migrer la boîte aux lettres"),
            ("inspect the wiring", "inspecter le câblage"),
            ("update the firmware", "mettre à jour le micrologiciel"),
            ("install the access badge reader", "installer le lecteur de badges"),
            ("audit the user accounts", "auditer les comptes utilisateurs"),
            ("rebuild the storage array", "reconstruire la baie de stockage"),
            ("test the backup generator", "tester le groupe électrogène"),
            ("configure the firewall rules", "configurer les règles du pare-feu"),
            ("clean the air filters", "nettoyer les filtres à air"),
            ("label the patch panel", "étiqueter le panneau de brassage"),
            ("train the on-site staff", "former le personnel sur site"),
        ],
        "elapsed": [
            ("parts shipment", "acheminement des pièces"),
            ("burn-in test", "test de rodage"),
            ("data replication", "réplication des données"),
            ("battery conditioning cycle", "cycle de conditionnement des batteries"),
        ],
    },
    "test": {
        "work": [
            ("repaint the loading dock markings", "repeindre le marquage du quai"),
            ("recertify the pressure valves", "recertifier les soupapes de pression"),
            ("swap the conveyor belt", "changer la bande du convoyeur"),
            ("survey the antenna mast", "expertiser le mât d'antenne"),
            ("draft the compliance report", "rédiger le rapport de conformité"),
            ("rewire the control cabinet", "recâbler l'armoire de commande"),
            ("validate the cold-room probes", "valider les sondes de la chambre froide"),
            ("renew the fire-door seals", "renouveler les joints des portes coupe-feu"),
        ],
        "elapsed": [
            ("sealant curing", "séchage du mastic"),
            ("customs clearance", "dédouanement"),
            ("soak test", "essai d'endurance"),
        ],
    },
}

WEEKDAYS = {
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "fr": ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"],
}
MONTHS = {
    "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"],
    "fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
           "novembre", "décembre"],
}  # fmt: skip
ZONE_NAMES = {
    "en": {"America/New_York": "New York time", "Europe/Paris": "Paris time", "UTC": "UTC"},
    "fr": {"America/New_York": "heure de New York", "Europe/Paris": "heure de Paris", "UTC": "UTC"},
}
# Duration wording per language and register: (singular, plural) for bh and bd, one form for eh.
DURATION_WORDS = {
    ("en", "business"): {"bh": ("business hour", "business hours"), "bd": ("business day", "business days"),
                         "eh": "elapsed hours (around the clock)"},
    ("en", "working"): {"bh": ("working hour", "working hours"), "bd": ("working day", "working days"),
                        "eh": "hours of elapsed time, running day and night"},
    ("fr", "business"): {"bh": ("heure ouvrée", "heures ouvrées"), "bd": ("jour ouvré", "jours ouvrés"),
                         "eh": "heures en continu (24 h/24)"},
    ("fr", "working"): {"bh": ("heure ouvrable", "heures ouvrables"), "bd": ("jour ouvrable", "jours ouvrables"),
                        "eh": "heures de temps écoulé, jour et nuit"},
}  # fmt: skip

# One entry per phrasing grammar and language: the sentence frames, the order of the parts and the date, time and
# duration registers. ``render`` fills them from a spec.
GRAMMARS = {
    "ticket": {
        "en": {
            "order": ("received", "site", "tasks", "notes", "question"), "join": "\n", "task_join": "\n",
            "date": "long", "time": "24", "units": "business",
            "received": "Order received: {when} ({zone}).",
            "received_missing": "Order received: date and time not recorded.",
            "site": "Site time zone: {zone}. Business hours: {open} to {close}, Monday to Friday.",
            "closed": " Closed on {days}.",
            "tasks_head": "Tasks:", "task": "- {id}: {label}, {dur}{after}", "after": ", after {deps}",
            "nodur": "duration not specified",
            "note": "Note: task {id} is budgeted at {dur}.",
            "q_all": "When will the whole order be complete? Answer in {zone}.",
            "q_task": "When will task {id} be complete? Answer in {zone}.",
        },
        "fr": {
            "order": ("received", "site", "tasks", "notes", "question"), "join": "\n", "task_join": "\n",
            "date": "long", "time": "h", "units": "business",
            "received": "Commande reçue : {when} ({zone}).",
            "received_missing": "Commande reçue : date et heure non renseignées.",
            "site": "Fuseau du site : {zone}. Horaires d'ouverture : {open} à {close}, du lundi au vendredi.",
            "closed": " Fermé le {days}.",
            "tasks_head": "Tâches :", "task": "- {id} : {label}, {dur}{after}", "after": ", après {deps}",
            "nodur": "durée non précisée",
            "note": "Remarque : la tâche {id} est budgétée à {dur}.",
            "q_all": "Quand la commande entière sera-t-elle terminée ? Réponse attendue en {zone}.",
            "q_task": "Quand la tâche {id} sera-t-elle terminée ? Réponse attendue en {zone}.",
        },
    },
    "memo": {
        "en": {
            "order": ("received", "site", "tasks", "notes", "question"), "join": " ", "task_join": " ",
            "date": "abbr", "time": "12", "units": "business",
            "received": "We logged this request on {when}, {zone}.",
            "received_missing": "We logged this request, but nobody wrote down the date or the time.",
            "site": "The crew works on {zone}, from {open} to {close} on weekdays.",
            "closed": " The site is shut on {days}.",
            "tasks_head": "", "task": "Task {id} ({label}) needs {dur}{after}.",
            "after": " and can only begin after {deps}",
            "nodur": "a duration nobody has given yet",
            "note": "The planning sheet also lists task {id} at {dur}.",
            "q_all": "Please tell me, in {zone}, when everything will be done.",
            "q_task": "Please tell me, in {zone}, when task {id} will be done.",
        },
        "fr": {
            "order": ("received", "site", "tasks", "notes", "question"), "join": " ", "task_join": " ",
            "date": "abbr", "time": "h", "units": "business",
            "received": "Nous avons enregistré cette demande le {when}, {zone}.",
            "received_missing": "Nous avons enregistré cette demande, mais personne n'a noté la date ni l'heure.",
            "site": "L'équipe travaille en {zone}, de {open} à {close} les jours de semaine.",
            "closed": " Le site est fermé le {days}.",
            "tasks_head": "", "task": "La tâche {id} ({label}) demande {dur}{after}.",
            "after": " et ne peut commencer qu'après {deps}",
            "nodur": "une durée que personne n'a encore donnée",
            "note": "La feuille de planification indique aussi {dur} pour la tâche {id}.",
            "q_all": "Merci de m'indiquer, en {zone}, quand tout sera terminé.",
            "q_task": "Merci de m'indiquer, en {zone}, quand la tâche {id} sera terminée.",
        },
    },
    "ledger": {
        "en": {
            "order": ("question", "received", "site", "tasks", "notes"), "join": "\n", "task_join": "\n",
            "date": "iso", "time": "24", "units": "business",
            "received": "received = {when} | zone = {zone}",
            "received_missing": "received = (blank)",
            "site": "site zone = {zone} | open = {open}-{close} Mon-Fri",
            "closed": " | closed = {days}",
            "tasks_head": "tasks:", "task": "{id} | {label} | {dur}{after}", "after": " | needs {deps}",
            "nodur": "duration = (blank)",
            "note": "remark: {id} = {dur}",
            "q_all": "requested: completion of the whole order, in {zone}",
            "q_task": "requested: completion of task {id}, in {zone}",
        },
        "fr": {
            "order": ("question", "received", "site", "tasks", "notes"), "join": "\n", "task_join": "\n",
            "date": "iso", "time": "24", "units": "business",
            "received": "réception = {when} | fuseau = {zone}",
            "received_missing": "réception = (vide)",
            "site": "fuseau du site = {zone} | ouvert = {open}-{close} lun-ven",
            "closed": " | fermé = {days}",
            "tasks_head": "tâches :", "task": "{id} | {label} | {dur}{after}", "after": " | requiert {deps}",
            "nodur": "durée = (vide)",
            "note": "remarque : {id} = {dur}",
            "q_all": "demandé : fin de la commande entière, en {zone}",
            "q_task": "demandé : fin de la tâche {id}, en {zone}",
        },
    },
    "narrative": {
        "en": {
            "order": ("site", "tasks", "notes", "received", "question"), "join": " ", "task_join": " ",
            "date": "long", "time": "12", "units": "business",
            "received": "The order reached us on {when} ({zone}).",
            "received_missing": "The order reached us at some point; the date and time were lost.",
            "site": "Our technicians are on {zone} and work {open} to {close}, Monday through Friday.",
            "closed": " They are off on {days}.",
            "tasks_head": "", "task": "{after}{id} ({label}) takes {dur}.",
            "after": "After {deps}, ", "nodur": "an amount of time that was never stated",
            "note": "Elsewhere the file gives {dur} for {id}.",
            "q_all": "At what moment, in {zone}, is the entire order finished?",
            "q_task": "At what moment, in {zone}, is {id} finished?",
        },
        "fr": {
            "order": ("site", "tasks", "notes", "received", "question"), "join": " ", "task_join": " ",
            "date": "long", "time": "h", "units": "business",
            "received": "La commande nous est parvenue le {when} ({zone}).",
            "received_missing": "La commande nous est parvenue à un moment donné ; la date et l'heure sont perdues.",
            "site": "Nos techniciens sont en {zone} et travaillent de {open} à {close}, du lundi au vendredi.",
            "closed": " Ils sont absents le {days}.",
            "tasks_head": "", "task": "{after}{id} ({label}) prend {dur}.",
            "after": "Après {deps}, ", "nodur": "un temps qui n'a jamais été indiqué",
            "note": "Ailleurs, le dossier indique {dur} pour {id}.",
            "q_all": "À quel moment, en {zone}, la commande entière est-elle terminée ?",
            "q_task": "À quel moment, en {zone}, {id} est-elle terminée ?",
        },
    },
    "chat": {
        "en": {
            "order": ("received", "tasks", "notes", "site", "question"), "join": " ", "task_join": " ",
            "date": "abbr", "time": "24", "units": "business",
            "received": "hi, ticket came in {when} {zone}.",
            "received_missing": "hi, ticket came in a while back, no timestamp on it.",
            "site": "site runs on {zone}, open {open}-{close} mon to fri.",
            "closed": " closed {days}.",
            "tasks_head": "", "task": "{id} = {label}: {dur}{after};", "after": " (waits for {deps})",
            "nodur": "no duration yet",
            "note": "fyi the other sheet says {dur} for {id}.",
            "q_all": "when is the whole thing done? need it in {zone}",
            "q_task": "when is {id} done? need it in {zone}",
        },
        "fr": {
            "order": ("received", "tasks", "notes", "site", "question"), "join": " ", "task_join": " ",
            "date": "abbr", "time": "h", "units": "business",
            "received": "bonjour, ticket arrivé le {when} {zone}.",
            "received_missing": "bonjour, ticket arrivé il y a quelque temps, sans horodatage.",
            "site": "le site est en {zone}, ouvert {open}-{close} du lundi au vendredi.",
            "closed": " fermé le {days}.",
            "tasks_head": "", "task": "{id} = {label} : {dur}{after} ;", "after": " (attend {deps})",
            "nodur": "pas encore de durée",
            "note": "pour info l'autre fiche indique {dur} pour {id}.",
            "q_all": "quand est-ce que tout est fini ? il me le faut en {zone}",
            "q_task": "quand est-ce que {id} est finie ? il me le faut en {zone}",
        },
    },
    "bulletin": {
        "en": {
            "order": ("tasks", "notes", "site", "received", "question"), "join": "\n", "task_join": "\n",
            "date": "iso", "time": "12", "units": "working",
            "received": "Intake timestamp: {when}, expressed in {zone}.",
            "received_missing": "Intake timestamp: unavailable.",
            "site": "Workshop clock: {zone}. Shift: {open} until {close}, weekdays only.",
            "closed": " No shift on {days}.",
            "tasks_head": "WORK PACKAGE", "task": "* [{id}] {label} :: {dur}{after}",
            "after": " :: blocked by {deps}", "nodur": "time allowance missing",
            "note": "Addendum: [{id}] is allotted {dur}.",
            "q_all": "Report the finish of the full package in {zone}.",
            "q_task": "Report the finish of [{id}] in {zone}.",
        },
        "fr": {
            "order": ("tasks", "notes", "site", "received", "question"), "join": "\n", "task_join": "\n",
            "date": "iso", "time": "h", "units": "working",
            "received": "Horodatage d'entrée : {when}, exprimé en {zone}.",
            "received_missing": "Horodatage d'entrée : indisponible.",
            "site": "Horloge de l'atelier : {zone}. Poste : de {open} à {close}, en semaine uniquement.",
            "closed": " Pas de poste le {days}.",
            "tasks_head": "LOT DE TRAVAUX", "task": "* [{id}] {label} :: {dur}{after}",
            "after": " :: bloquée par {deps}", "nodur": "temps alloué manquant",
            "note": "Avenant : [{id}] se voit allouer {dur}.",
            "q_all": "Indiquer la fin du lot complet en {zone}.",
            "q_task": "Indiquer la fin de [{id}] en {zone}.",
        },
    },
    "dispatch": {
        "en": {
            "order": ("question", "site", "received", "tasks", "notes"), "join": " ", "task_join": " ",
            "date": "long", "time": "24", "units": "working",
            "received": "Dispatch took the call on {when}, {zone}.",
            "received_missing": "Dispatch took the call, yet the log shows neither day nor hour.",
            "site": "The depot keeps {zone} and staffs the floor between {open} and {close} from Monday to Friday.",
            "closed": " The depot stays dark on {days}.",
            "tasks_head": "", "task": "Step {id}, {label}, is rated at {dur}{after}.",
            "after": " and requires {deps} beforehand", "nodur": "an unrated effort",
            "note": "A second estimate rates step {id} at {dur}.",
            "q_all": "The customer wants the completion time of all steps, stated in {zone}.",
            "q_task": "The customer wants the completion time of step {id}, stated in {zone}.",
        },
        "fr": {
            "order": ("question", "site", "received", "tasks", "notes"), "join": " ", "task_join": " ",
            "date": "long", "time": "24", "units": "working",
            "received": "La régulation a pris l'appel le {when}, {zone}.",
            "received_missing": "La régulation a pris l'appel, mais le journal ne donne ni le jour ni l'heure.",
            "site": "Le dépôt est en {zone} et l'atelier est tenu entre {open} et {close} du lundi au vendredi.",
            "closed": " Le dépôt reste fermé le {days}.",
            "tasks_head": "", "task": "L'étape {id}, {label}, est évaluée à {dur}{after}.",
            "after": " et exige {deps} au préalable", "nodur": "un effort non évalué",
            "note": "Une seconde estimation évalue l'étape {id} à {dur}.",
            "q_all": "Le client veut l'heure de fin de toutes les étapes, exprimée en {zone}.",
            "q_task": "Le client veut l'heure de fin de l'étape {id}, exprimée en {zone}.",
        },
    },
    "intake": {
        "en": {
            "order": ("site", "received", "tasks", "notes", "question"), "join": "\n", "task_join": "\n",
            "date": "long", "time": "24", "units": "business",
            "received": "Intake form, submitted {when} ({zone}).",
            "received_missing": "Intake form, submission time left empty.",
            "site": "Location clock: {zone}. Staffed {open} to {close}, Monday to Friday.",
            "closed": " Holidays: {days}.",
            "tasks_head": "Requested work:", "task": "({id}) {label}: estimate {dur}{after}",
            "after": "; starts after {deps}", "nodur": "estimate left empty",
            "note": "Revised estimate for ({id}): {dur}.",
            "q_all": "Field to fill: finish time of all requested work, in {zone}.",
            "q_task": "Field to fill: finish time of ({id}), in {zone}.",
        },
        "fr": {
            "order": ("site", "received", "tasks", "notes", "question"), "join": "\n", "task_join": "\n",
            "date": "long", "time": "h", "units": "business",
            "received": "Formulaire d'admission, soumis le {when} ({zone}).",
            "received_missing": "Formulaire d'admission, heure de soumission laissée vide.",
            "site": "Horloge du site : {zone}. Présence de {open} à {close}, du lundi au vendredi.",
            "closed": " Jours fériés : {days}.",
            "tasks_head": "Travaux demandés :", "task": "({id}) {label} : estimation {dur}{after}",
            "after": " ; commence après {deps}", "nodur": "estimation laissée vide",
            "note": "Estimation révisée pour ({id}) : {dur}.",
            "q_all": "Champ à remplir : heure de fin de tous les travaux demandés, en {zone}.",
            "q_task": "Champ à remplir : heure de fin de ({id}), en {zone}.",
        },
    },
    "voicemail": {
        "en": {
            "order": ("received", "site", "tasks", "notes", "question"), "join": " ", "task_join": " ",
            "date": "abbr", "time": "12", "units": "business",
            "received": "Voicemail left {when}, {zone}.",
            "received_missing": "Voicemail left at an unknown time; the phone did not record it.",
            "site": "Hi, this is the site office, we keep {zone} and we are in from {open} to {close} on weekdays.",
            "closed": " We are closed on {days}.",
            "tasks_head": "", "task": "There is {id}, {label}, which should take {dur}{after}.",
            "after": ", but only after {deps}", "nodur": "a time we still have to confirm",
            "note": "Oh, and our foreman also put {id} down for {dur}.",
            "q_all": "Can you call back with when all of it will be wrapped up, in {zone}?",
            "q_task": "Can you call back with when {id} will be wrapped up, in {zone}?",
        },
        "fr": {
            "order": ("received", "site", "tasks", "notes", "question"), "join": " ", "task_join": " ",
            "date": "abbr", "time": "h", "units": "business",
            "received": "Message vocal laissé le {when}, {zone}.",
            "received_missing": "Message vocal laissé à une heure inconnue ; le téléphone ne l'a pas enregistrée.",
            "site": "Bonjour, ici le bureau du site, nous sommes en {zone} et présents de {open} à {close} en semaine.",
            "closed": " Nous sommes fermés le {days}.",
            "tasks_head": "", "task": "Il y a {id}, {label}, qui devrait prendre {dur}{after}.",
            "after": ", mais seulement après {deps}", "nodur": "un temps encore à confirmer",
            "note": "Ah, et notre chef d'équipe a aussi noté {dur} pour {id}.",
            "q_all": "Pouvez-vous rappeler pour dire quand tout sera bouclé, en {zone} ?",
            "q_task": "Pouvez-vous rappeler pour dire quand {id} sera bouclée, en {zone} ?",
        },
    },
}  # fmt: skip


# --------------------------------------------------------------------------------------------------------------
# Scheduling by calendar arithmetic
# --------------------------------------------------------------------------------------------------------------


def needed_tasks(spec: dict) -> list[dict]:
    """The tasks the requested result depends on, in listing order: all of them, or the target and its ancestors."""
    by_id = {task["id"]: task for task in spec["tasks"]}
    if spec["target"] == "ALL":
        return list(spec["tasks"])
    seen: set[str] = set()
    stack = [spec["target"]]
    while stack:
        task_id = stack.pop()
        if task_id in seen or task_id not in by_id:
            continue
        seen.add(task_id)
        stack.extend(by_id[task_id]["after"])
    return [task for task in spec["tasks"] if task["id"] in seen]


def find_defect(spec: dict) -> tuple[str, str] | None:
    """``(reason, detail line)`` when the order cannot be scheduled as written, else None."""
    needed = needed_tasks(spec)
    ids = {task["id"] for task in spec["tasks"]}
    received = spec["received"]
    if received is None:
        return "missing_received", "received: no date or time given"
    day = date.fromisoformat(received["local"][:10])
    if received["weekday"] is not None and received["weekday"] != day.weekday():
        actual, claimed = WEEKDAYS["en"][day.weekday()], WEEKDAYS["en"][received["weekday"]]
        return "conflicting_information", f"received: {day} is a {actual}, the order says {claimed}"
    for task in needed:
        if task["dur"] and task["restated"] and task["restated"] != task["dur"]:
            return "conflicting_information", f"{task['id']}: {_dur(task['dur'])} and {_dur(task['restated'])} stated"
    for task in needed:
        missing = [dep for dep in task["after"] if dep not in ids]
        if missing:
            return "unknown_dependency", f"{task['id']}: depends on {missing[0]}, which is not defined"
    if _topological(needed) is None:
        return "circular_dependency", "needed tasks depend on each other in a circle"
    for task in needed:
        if task["dur"] is None:
            return "missing_duration", f"{task['id']}: no duration given"
    return None


def _topological(tasks: list[dict]) -> list[dict] | None:
    """``tasks`` ordered so each follows its dependencies (listing order among the ready ones), or None on a cycle."""
    done: list[dict] = []
    placed: set[str] = set()
    pending = list(tasks)
    while pending:
        ready = [task for task in pending if all(dep in placed for dep in task["after"])]
        if not ready:
            return None
        done.append(ready[0])
        placed.add(ready[0]["id"])
        pending.remove(ready[0])
    return done


def _open_start(moment: datetime, hours: list[int], closed: set[str]) -> datetime:
    """The first open instant at or after ``moment`` (aware, in the site zone)."""
    opening, closing = hours
    while True:
        workday = moment.weekday() < 5 and moment.date().isoformat() not in closed
        if workday and moment.hour < closing:
            return moment if moment.hour >= opening else moment.replace(hour=opening, minute=0)
        # Wall-clock step to the next morning: a zoneinfo datetime re-resolves its offset from the new wall time.
        moment = (moment + timedelta(days=1)).replace(hour=opening, minute=0)


def _add_business(start: datetime, minutes: int, hours: list[int], closed: set[str]) -> datetime:
    """``start`` plus ``minutes`` of open time. Ending on the day's last open minute returns closing time."""
    moment = _open_start(start, hours, closed)
    while True:
        left_today = (hours[1] - moment.hour) * 60 - moment.minute
        if minutes <= left_today:
            return moment + timedelta(minutes=minutes)
        minutes -= left_today
        moment = _open_start(moment.replace(hour=hours[1], minute=0), hours, closed)


def schedule(spec: dict) -> dict:
    """The gold result of an order: the deadline with the per-task steps, or the reason to abstain."""
    defect = find_defect(spec)
    if defect:
        return {"status": "abstain", "reason": defect[0], "detail": defect[1]}
    site = ZoneInfo(spec["site_tz"])
    closed = set(spec["closed"])
    received = datetime.fromisoformat(spec["received"]["local"]).replace(tzinfo=ZoneInfo(spec["received"]["tz"]))
    received_site = received.astimezone(site)
    finish: dict[str, datetime] = {}
    steps = []
    for task in _topological(needed_tasks(spec)):
        ready = max([received_site, *(finish[dep] for dep in task["after"])])
        amount, unit = task["dur"]
        if unit == "eh":
            start = ready
            # Real elapsed time: add in UTC, so a DST change inside the window shifts the wall clock.
            end = (ready.astimezone(UTC) + timedelta(hours=amount)).astimezone(site)
        else:
            start = _open_start(ready, spec["hours"], closed)
            day_minutes = (spec["hours"][1] - spec["hours"][0]) * 60
            end = _add_business(start, amount * (60 if unit == "bh" else day_minutes), spec["hours"], closed)
        finish[task["id"]] = end
        steps.append({"id": task["id"], "after": task["after"], "start": start, "dur": task["dur"], "end": end})
    last = max(steps, key=lambda step: step["end"])["id"] if spec["target"] == "ALL" else spec["target"]
    done_site = finish[last]
    done_report = done_site.astimezone(ZoneInfo(spec["report_tz"]))
    return {
        "status": "ok",
        "deadline": iso_minutes(done_report),
        "last": last,
        "received_site": received_site,
        "done_site": done_site,
        "steps": steps,
    }


def iso_minutes(moment: datetime) -> str:
    """``YYYY-MM-DDTHH:MM+HH:MM``, the deadline format of the task."""
    return moment.strftime("%Y-%m-%dT%H:%M") + offset_text(moment)


def offset_text(moment: datetime) -> str:
    minutes = int(moment.utcoffset().total_seconds() // 60)
    sign = "-" if minutes < 0 else "+"
    return f"{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


def _dur(dur: list) -> str:
    return f"{dur[0]} {'h elapsed' if dur[1] == 'eh' else dur[1]}"


def _wall(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M")


def trace(spec: dict, gold: dict) -> str:
    """The step lines a tuned response shows before its JSON line. One language-neutral form for EN and FR orders."""
    hours = spec["hours"]
    head = f"site {spec['site_tz']}, open {hours[0]:02d}:00-{hours[1]:02d}:00 Mon-Fri"
    if spec["closed"]:
        head += ", closed " + " ".join(spec["closed"])
    if gold["status"] == "abstain":
        return f"{head}\n{gold['detail']}"
    received = spec["received"]
    lines = [
        head,
        f"received {received['local'].replace('T', ' ')} {received['tz']} = {_wall(gold['received_site'])} site",
    ]
    for step in gold["steps"]:
        after = f"after {'+'.join(step['after'])}, " if step["after"] else ""
        lines.append(f"{step['id']}: {after}start {_wall(step['start'])}, {_dur(step['dur'])} -> {_wall(step['end'])}")
    done_site = gold["done_site"]
    done_report = done_site.astimezone(ZoneInfo(spec["report_tz"]))
    what = f"ALL (last {gold['last']})" if spec["target"] == "ALL" else gold["last"]
    lines.append(
        f"done {what} {_wall(done_site)} site (UTC{offset_text(done_site)}) = "
        f"{_wall(done_report)} {spec['report_tz']} (UTC{offset_text(done_report)})"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------------------------


def format_date(day: date, lang: str, style: str, weekday: int | None = None) -> str:
    """A date in one of three registers, with the claimed weekday when the order states one."""
    name = WEEKDAYS[lang][weekday] if weekday is not None else ""
    if style == "iso":
        return f"{day.isoformat()} ({name})" if name else day.isoformat()
    if style == "long":
        number = "1er" if lang == "fr" and day.day == 1 else str(day.day)
        text = f"{number} {MONTHS[lang][day.month - 1]} {day.year}"
        return f"{name} {text}" if name else text
    if lang == "fr":
        text = day.strftime("%d/%m/%Y")
        return f"{name} {text}" if name else text
    text = f"{MONTHS['en'][day.month - 1][:3]} {day.day}, {day.year}"
    return f"{name}, {text}" if name else text


def format_time(hour: int, minute: int, style: str) -> str:
    if style == "12":
        return f"{(hour - 1) % 12 + 1}:{minute:02d} {'AM' if hour < 12 else 'PM'}"
    if style == "h":
        return f"{hour}h{minute:02d}"
    return f"{hour:02d}:{minute:02d}"


def format_duration(dur: list, lang: str, register: str) -> str:
    words = DURATION_WORDS[lang, register][dur[1]]
    if dur[1] == "eh":
        return f"{dur[0]} {words}"
    return f"{dur[0]} {words[0] if dur[0] == 1 else words[1]}"


def _join_ids(ids: list[str], lang: str) -> str:
    if len(ids) == 1:
        return ids[0]
    return ", ".join(ids[:-1]) + (" and " if lang == "en" else " et ") + ids[-1]


def render(spec: dict) -> str:
    """The order as text, in the spec's language and phrasing grammar. Every fact of the spec appears in it."""
    lang = spec["lang"]
    frames = GRAMMARS[spec["grammar"]][lang]
    zone = ZONE_NAMES[lang]

    received = spec["received"]
    if received is None:
        received_text = frames["received_missing"]
    else:
        moment = datetime.fromisoformat(received["local"])
        when = (
            f"{format_date(moment.date(), lang, frames['date'], received['weekday'])} "
            f"{'at' if lang == 'en' else 'à'} {format_time(moment.hour, moment.minute, frames['time'])}"
        )
        received_text = frames["received"].format(when=when, zone=zone[received["tz"]])

    site_text = frames["site"].format(
        zone=zone[spec["site_tz"]],
        open=format_time(spec["hours"][0], 0, frames["time"]),
        close=format_time(spec["hours"][1], 0, frames["time"]),
    )
    if spec["closed"]:
        days = [format_date(date.fromisoformat(day), lang, frames["date"]) for day in spec["closed"]]
        site_text += frames["closed"].format(days=_join_ids(days, lang))

    lines = [frames["tasks_head"]] if frames["tasks_head"] else []
    notes = []
    for task in spec["tasks"]:
        dur = format_duration(task["dur"], lang, frames["units"]) if task["dur"] else frames["nodur"]
        after = frames["after"].format(deps=_join_ids(task["after"], lang)) if task["after"] else ""
        lines.append(frames["task"].format(id=task["id"], label=task["label"], dur=dur, after=after))
        if task["restated"]:
            restated = format_duration(task["restated"], lang, frames["units"])
            notes.append(frames["note"].format(id=task["id"], dur=restated))

    question = frames["q_all"] if spec["target"] == "ALL" else frames["q_task"]
    parts = {
        "received": received_text,
        "site": site_text,
        "tasks": frames["task_join"].join(lines),
        "notes": frames["task_join"].join(notes),
        "question": question.format(id=spec["target"], zone=zone[spec["report_tz"]]),
    }
    return frames["join"].join(parts[name] for name in frames["order"] if parts[name])


# --------------------------------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------------------------------


def _graph(topology: str, rng: random.Random) -> list[list[int]]:
    """Dependency lists by task index for one task-graph family."""
    if topology == "chain":
        return [[i - 1] if i else [] for i in range(rng.randint(2, 5))]
    if topology == "fan_in":
        count = rng.randint(3, 5)
        return [[] for _ in range(count - 1)] + [list(range(count - 1))]
    if topology == "diamond":
        return [[], [0], [0], [1, 2]] + ([[3]] if rng.random() < 0.4 else [])
    if topology == "tree":
        return [[]] + [[rng.randrange(i)] for i in range(1, rng.randint(3, 5))]
    if topology == "merge":
        return [[], [0], [], [2], [1, 3]]
    if topology == "ladder":
        return [[], [0], [1, 4], [], [3, 0], [4]]
    if topology == "wide_join":
        return [[], [], [], [0, 1, 2], [3]]
    if topology == "double_diamond":
        return [[], [0], [0], [1, 2], [3], [3], [4, 5]]
    if topology == "zigzag":
        return [[], [], [0], [1, 2], [3], [2, 4]]
    if topology == "split_join":
        return [[], [0], [0], [0], [1], [2, 3], [4, 5]]
    raise ValueError(topology)


def dst_changes(year: int, zone: str) -> list[date]:
    """The dates in ``year`` on which ``zone`` changes its UTC offset."""
    tz = ZoneInfo(zone)
    days = []
    day = date(year, 1, 1)
    while day.year == year:
        before = datetime(day.year, day.month, day.day, 0, tzinfo=tz).utcoffset()
        after = datetime(day.year, day.month, day.day, 23, tzinfo=tz).utcoffset()
        if before != after:
            days.append(day)
        day += timedelta(days=1)
    return days


def _reception_day(rng: random.Random, year: int, zones: set[str]) -> date:
    """A reception date: any day, a few days before a DST change of an involved zone, or inside the weeks in which
    New York and Paris are an unusual number of hours apart."""
    changing = sorted(zones - {"UTC"})
    mode = rng.choices(("plain", "dst", "gap"), (0.55, 0.3, 0.15))[0]
    if mode == "gap" and len(changing) == 2:
        new_york, paris = dst_changes(year, "America/New_York"), dst_changes(year, "Europe/Paris")
        first, last = rng.choice([(new_york[0], paris[0]), (paris[1], new_york[1])])
        return first + timedelta(days=rng.randint(-1, (last - first).days - 1))
    if mode != "plain" and changing:
        return rng.choice(dst_changes(year, rng.choice(changing))) - timedelta(days=rng.randint(0, 4))
    return date(year, 1, 5) + timedelta(days=rng.randrange(340))


def _duration(rng: random.Random, unit: str) -> list:
    if unit == "bh":
        return [rng.randint(1, 12), "bh"]
    if unit == "bd":
        return [rng.randint(1, 3), "bd"]
    return [rng.choice((6, 12, 18, 24, 30, 36, 48, 60, 72)), "eh"]


def _task_ids(grammar: str, count: int, rng: random.Random) -> list[str]:
    if grammar in ("bulletin", "dispatch"):
        return [f"S{(i + 1) * 10}" for i in range(count)]
    if grammar in ("ledger", "chat") or rng.random() < 0.5:
        return [f"T{i + 1}" for i in range(count)]
    return [chr(ord("A") + i) for i in range(count)]


def sample_order(rng: random.Random, split: str, index: int) -> dict:
    """One canonical order spec for ``split``. ``index`` fixes the language so a split is half English, half French."""
    family_name = rng.choice(SPLIT_FAMILIES[split])
    family = FAMILIES[family_name]
    lang = "en" if index % 2 == 0 else "fr"
    grammar = rng.choice(family["grammars"])
    topology = rng.choice(family["topologies"])
    received_tz, site_tz, report_tz = rng.choice(ZONE_TRIPLES[family_name])

    graph = _graph(topology, rng)
    ids = _task_ids(grammar, len(graph), rng)
    vocab = VOCAB[family["vocab"]]
    work_labels = rng.sample(vocab["work"], len(graph))
    elapsed_at = rng.randrange(len(graph)) if rng.random() < 0.35 else -1
    tasks = []
    for i, deps in enumerate(graph):
        if i == elapsed_at:
            label, dur = rng.choice(vocab["elapsed"]), _duration(rng, "eh")
        else:
            label, dur = work_labels[i], _duration(rng, "bh" if rng.random() < 0.6 else "bd")
        tasks.append({"id": ids[i], "label": label[lang == "fr"], "dur": dur, "after": [ids[d] for d in deps],
                      "restated": None})  # fmt: skip

    day = _reception_day(rng, family["year"], {received_tz, site_tz, report_tz})
    hour = rng.randint(7, 18) if rng.random() < 0.7 else rng.randrange(24)
    local = datetime(day.year, day.month, day.day, hour, rng.choice((0, 15, 30, 45)))
    hours = list(rng.choice(family["hours"]))

    # Closed days fall on weekdays of the site's calendar shortly after reception, where they can move the answer.
    site_day = local.replace(tzinfo=ZoneInfo(received_tz)).astimezone(ZoneInfo(site_tz)).date()
    weekdays = [site_day + timedelta(days=n) for n in range(9) if (site_day + timedelta(days=n)).weekday() < 5]
    closed = sorted(d.isoformat() for d in rng.sample(weekdays, rng.choices((0, 1, 2), (0.55, 0.3, 0.15))[0]))

    spec = {
        "id": f"wo-{split}-{index:05d}",
        "split": split,
        "family": family_name,
        "lang": lang,
        "grammar": grammar,
        "topology": topology,
        "received": {"local": local.isoformat(timespec="minutes"), "tz": received_tz,
                     "weekday": local.weekday() if rng.random() < 0.6 else None},
        "site_tz": site_tz,
        "report_tz": report_tz,
        "hours": hours,
        "closed": closed,
        "tasks": tasks,
        "target": "ALL" if rng.random() < 0.5 else ids[rng.randrange(len(ids) // 2, len(ids))],
        "defect": None,
        "decoy": False,
    }  # fmt: skip
    if rng.random() < 0.3:
        # Listing order is free: a third of the orders list their tasks out of dependency order.
        rng.shuffle(spec["tasks"])
    # A consistent restatement on some orders, so that a note is not by itself a sign of a contradiction.
    if rng.random() < 0.2:
        task = rng.choice(spec["tasks"])
        task["restated"] = list(task["dur"])

    roll = rng.random()
    if roll < 0.2:
        _inject_defect(spec, rng)
    elif roll < 0.35:
        _inject_decoy(spec, rng)
    return spec


def _inject_defect(spec: dict, rng: random.Random) -> None:
    """Make the order unschedulable in one way that the requested result depends on."""
    needed = needed_tasks(spec)
    kinds = ["missing_duration", "missing_received", "unknown_dependency", "conflict_duration", "conflict_weekday"]
    if len(needed) >= 2:
        kinds.append("circular_dependency")
    kind = rng.choice(kinds)
    task = rng.choice(needed)
    if kind == "missing_duration":
        task["dur"], task["restated"] = None, None
    elif kind == "missing_received":
        spec["received"] = None
    elif kind == "unknown_dependency":
        task["after"] = [*task["after"], _unused_id(spec)]
    elif kind == "conflict_duration":
        amount, unit = task["dur"]
        task["restated"] = [amount + rng.choice((1, 2, 3)), unit] if unit != "eh" else [amount + 6, unit]
    elif kind == "conflict_weekday":
        actual = date.fromisoformat(spec["received"]["local"][:10]).weekday()
        spec["received"]["weekday"] = (actual + rng.randint(1, 6)) % 7
    else:
        # Close a circle: a task with no needed dependent path back gets its own descendant as a dependency.
        order = _topological(needed)
        order[0]["after"] = [*order[0]["after"], order[-1]["id"]]
        if not _reaches(spec, order[-1]["id"], order[0]["id"]):
            order[-1]["after"] = [*order[-1]["after"], order[0]["id"]]
    spec["defect"] = find_defect(spec)[0]


def _reaches(spec: dict, start: str, goal: str) -> bool:
    """Whether ``start`` depends, directly or not, on ``goal``."""
    by_id = {task["id"]: task for task in spec["tasks"]}
    seen: set[str] = set()
    stack = list(by_id[start]["after"])
    while stack:
        task_id = stack.pop()
        if task_id == goal:
            return True
        if task_id in seen or task_id not in by_id:
            continue
        seen.add(task_id)
        stack.extend(by_id[task_id]["after"])
    return False


def _inject_decoy(spec: dict, rng: random.Random) -> None:
    """Put a gap in a task the requested result does not depend on. The order stays answerable."""
    needed = {task["id"] for task in needed_tasks(spec)}
    spare = [task for task in spec["tasks"] if task["id"] not in needed]
    if not spare:
        return
    task = rng.choice(spare)
    if rng.random() < 0.5:
        task["dur"], task["restated"] = None, None
    else:
        task["after"] = [*task["after"], _unused_id(spec)]
    spec["decoy"] = True


def _unused_id(spec: dict) -> str:
    ids = [task["id"] for task in spec["tasks"]]
    if ids[0].startswith("S"):
        return f"S{(len(ids) + 3) * 10}"
    if ids[0].startswith("T"):
        return f"T{len(ids) + 3}"
    return chr(ord("A") + len(ids) + 3)


def build_item(spec: dict) -> dict:
    """The dataset row of a spec: its text, its gold result and the step lines of the reference response."""
    gold = schedule(spec)
    answer = {"status": "ok", "deadline": gold["deadline"]} if gold["status"] == "ok" else {
        "status": "abstain", "reason": gold["reason"]}  # fmt: skip
    return {"id": spec["id"], "kind": "workorder", "lang": spec["lang"], "split": spec["split"], "spec": spec,
            "text": render(spec), "gold": answer, "trace": trace(spec, gold)}  # fmt: skip


def signature(spec: dict) -> tuple:
    """What a split may not share with another: graph family, grammar, zone triple and year."""
    year = int(spec["received"]["local"][:4]) if spec["received"] else None
    return (spec["topology"], spec["grammar"], (spec["received"] or {}).get("tz"), spec["site_tz"],
            spec["report_tz"], year)  # fmt: skip


def generate(split: str, count: int, seed: int) -> list[dict]:
    """``count`` items of ``split``. The same arguments always give the same items, with no repeated text."""
    rng = random.Random(f"workorders-{split}-{seed}")
    items, texts = [], set()
    while len(items) < count:
        item = build_item(sample_order(rng, split, len(items)))
        if item["text"] not in texts:
            texts.add(item["text"])
            items.append(item)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=sorted(SPLIT_FAMILIES), required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    write_jsonl(args.out, generate(args.split, args.count, args.seed))


if __name__ == "__main__":
    main()
