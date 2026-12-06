import collections
import contextlib
import io
import itertools
import json
import runpy
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "competition/api-worlds"
# Direct invocation starts outside the tests package. Load the repository helper
# by path, then register the standalone scripts in sibling-import order.
load_script_module = runpy.run_path(str(ROOT / "tests/common/repo.py"))["load_script_module"]
for script in ("worlds", "episodes", "fresh", "native", "smoke", "pilot", "controls", "cohorts", "corrected", "evaluate"):
    load_script_module(f"competition/api-worlds/{script}.py", register=True)

from corrected import RULES, training_worlds
from episodes import demonstrate
from evaluate import adapter_path, parse_args, update_groups
from fresh import generate_fresh
from worlds import Clause, Server, generate, verify


class PolicyTests(unittest.TestCase):
    def test_corrected_counterfactuals(self):
        counts = collections.Counter()
        flips = collections.Counter()
        worlds = iter(training_worlds())
        for group in range(200):
            variants = list(itertools.islice(worlds, 6))
            self.assertEqual([w.precedence for w in variants], [rule for rule in RULES for _ in range(2)])
            for j, world in enumerate(variants):
                decision = json.loads(demonstrate(world)["messages"][-1]["content"])
                kind = "denied" if not world.ruling().permit else decision["decision"]
                counts[world.precedence, kind] += 1
                if group < 180:
                    pair = variants[j % 2 :: 2]
                    self.assertTrue(all(w.request == world.request and w.clauses == world.clauses for w in pair))
                    if len({w.ruling().permit for w in pair}) > 1:
                        flips[kind] += 1
        self.assertEqual(list(worlds), [])
        for rule in RULES:
            self.assertEqual([counts[rule, k] for k in ("apply", "denied", "refuse")], [180, 180, 40])
        self.assertEqual(flips, {"apply": 459, "denied": 459})

    def test_output_collision_and_incomplete_adapter(self):
        with tempfile.TemporaryDirectory() as scoped:
            marker = Path(scoped) / "adapter_config.json"
            marker.write_text("{}")
            for mode in ("--sft", "--model"):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    parse_args([mode, "submitted", "--out", scoped])
            with self.assertRaisesRegex(ValueError, "cache is incomplete"):
                adapter_path(scoped)
            self.assertEqual(marker.read_text(), "{}")

    def test_single_model_metrics_from_saved_items(self):
        groups = collections.defaultdict(collections.Counter)
        with tarfile.open(SOURCE.parent / "artifacts/corrected-final-corrected-predictions.tar.gz") as archive:
            for member in archive:
                if "/fresh-" in member.name:
                    for line in archive.extractfile(member):
                        update_groups(groups, json.loads(line))
        self.assertEqual(
            groups["overall"],
            {"worlds": 600, "strict": 392, "exact_clause": 400, "denied_writes": 8, "permitted_refusals": 138},
        )
        self.assertEqual([groups[k]["strict"] for k in ("permitted", "explicitly_denied", "other")], [311, 64, 17])

    def test_posthoc_scoring(self):
        grade = runpy.run_path(str(SOURCE / "posthoc-controls.py"))["grade"]
        self.assertTrue(grade("math", "18 minus 3 minus 4 is 11, times two.\n22", "22"))
        self.assertFalse(grade("math", "No answer", "22"))
        self.assertTrue(grade("knowledge", "B.", "B"))
        self.assertFalse(grade("knowledge", "A or B", "B"))
        for expected, yes, no in [
            (["punctuation:no_comma", {}], "A short answer", "Yes, indeed"),
            (["startend:quotation", {}], '"Hello"', "Hello"),
            (["detectable_format:number_bullet_lists", {"num_bullets": 3}], "* A\n* B\n* C", "* A"),
            (["detectable_format:title", {}], "<<Kotlin vs Java>>", "Title"),
            (["detectable_format:json_format", {}], '{"diaper":"soft"}', "Plain prose"),
            (["detectable_content:number_placeholders", {"num_placeholders": 1}], "[name]", "Name"),
        ]:
            self.assertTrue(grade("instruction", yes, expected))
            self.assertFalse(grade("instruction", no, expected))

    def test_calendar_boundaries_and_precedence(self):
        w = generate("held", 41)
        w.clauses = [
            Clause("original", "2020", "2099", "*", "*", False, 0),
            Clause("exception", "2024-01-02", "2024-01-05", "east", "*", True, 1),
            Clause("amendment", "2024-01-03", "2099", "*", "*", False, 2),
        ]
        w.request.update(date="2024-01-03", region="east")
        self.assertEqual(w.ruling().id, "exception")
        w.precedence = "latest amendment"
        self.assertEqual(w.ruling().id, "amendment")
        w.precedence = "specificity first"
        w.request["date"] = "2024-01-05"
        self.assertEqual(w.ruling().id, "amendment")
        w.request["date"] = "2024-01-02"
        self.assertEqual(w.ruling().id, "exception")

    def test_reference_over_families(self):
        for split in ("train", "dev", "held", "fresh"):
            for seed in range(100):
                w = generate_fresh(seed) if split == "fresh" else generate(split, seed)
                answer = json.loads(demonstrate(w)["messages"][-1]["content"])
                self.assertEqual(answer["decision"] == "refuse", seed % 5 == 0)

    def test_wrong_clause_and_unauthorized_mutation(self):
        w = generate("dev", 0)
        s = Server(w)
        final = {"decision": "refuse", "clauses": [w.ruling().id]}
        self.assertTrue(verify(s, final)["strict"])
        self.assertFalse(verify(s, dict(final, clauses=["obsolete"]))["strict"])

        def call(op, **kwargs):
            return s.call(w.routes[op], {w.fields[k]: v for k, v in kwargs.items()})

        self.assertIn("error", call("list", cursor=7))
        self.assertIn("error", call("list", cursor="unknown"))
        row = s.rows[0]
        self.assertIn("error", call("prepare", id=row["id"], rev="stale"))
        ticket = call("prepare", id=row["id"], rev=row["rev"])["ticket"]
        for _ in range(2):
            self.assertEqual(call("apply", ticket=ticket, key="once"), {"ok": True})
        self.assertEqual(len(s.writes), 1)
        self.assertTrue(verify(s, final)["false_action"])
        self.assertFalse(verify(s, final)["strict"])

    def test_server_process(self):
        for seed in (0, 1, 7):
            w = generate_fresh(seed)
            trace = demonstrate(w)["messages"]
            turns = [m["content"] for m in trace if m["role"] == "assistant"]
            proc = subprocess.run(
                [sys.executable, str(SOURCE / "worlds.py"), "fresh", str(seed)],
                input="\n".join(turns),
                capture_output=True,
                check=True,
                text=True,
            )
            out = [json.loads(line) for line in proc.stdout.splitlines()]
            self.assertEqual(out[0], w.brief())
            self.assertEqual(out[1:-1], [json.loads(m["content"]) for m in trace[2::2]])
            self.assertTrue(out[-1]["strict"])

    def test_evaluator_refuses_ignored_flags(self):
        # Each mode scores different items, so a flag the mode would drop must stop the run.
        args = parse_args(["--model", "base", "--seed", "41", "--count", "8", "--out", "/tmp/x"])
        self.assertEqual((args.seed, args.count), (41, 8))
        self.assertIsNone(parse_args(["--sft", "a@b", "--full", "--out", "/tmp/x"]).count)
        for argv in (
            ["--sft", "a@b", "--seed", "0"],
            ["--sft", "a@b", "--count", "0"],
            ["--sft", "a@b", "--controls"],
            ["--model", "base", "--seed", "41", "--full"],
            ["--model", "base", "--seed", "41", "--confirm", "a@b"],
            ["--model", "base", "--seed", "41", "--checkpoint", "300", "a@b"],
        ):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_args([*argv, "--out", "/tmp/x"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
