"""Exercise the release allowlist in a disposable checkout, with synthetic job records."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.calibrated_cascade import release_result


class ReleaseFixture(unittest.TestCase):
    def test_fill_and_verify(self):
        source = Path(__file__).resolve().parents[3]
        frozen = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        with tempfile.TemporaryDirectory() as tmp:
            checkout, job = Path(tmp) / "release", Path(tmp) / "job"
            subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", str(source), str(checkout)], check=True)
            subprocess.run(["git", "checkout", "-q", "--detach", frozen], cwd=checkout, check=True)
            for name in release_result.FILES:
                path = job / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"fixture": name}) + "\n")

            def invoke(action):
                return subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "scripts.calibrated_cascade.release_result",
                        action,
                        "--frozen",
                        frozen,
                        "--job-output",
                        str(job),
                    ],
                    cwd=checkout,
                    capture_output=True,
                    text=True,
                )

            receipt = job / "receipt.json"
            command = yaml.safe_load((checkout / release_result.YAML).read_text())["run"]["command"]
            receipt.write_text(
                json.dumps(
                    {
                        "head": frozen,
                        "gpu": "fixture H200",
                        "seeds": [1, 2, 3],
                        "smoke": {"items": 32, "max_abs_diff": 0.001},
                        "short": {"command_sha256": hashlib.sha256(command.encode()).hexdigest(), "wall_ns": 10**9},
                    }
                )
            )
            hashes = {}
            for arm in ("final", "base", "base-reader", "stage1-reader", "trained"):
                prefix = f"{arm}/responses" if arm in ("final", "base") else arm
                hashes[arm] = {
                    str(s): hashlib.sha256((job / f"full/{prefix}-seed{s}.jsonl").read_bytes()).hexdigest()
                    for s in (1, 2, 3)
                }
            result = {
                "base_accuracy": 0.3,
                "final_accuracy": 0.4,
                "stage1_accuracy": 0.4,
                "held_accuracy": 0.4,
                "stage1_held_accuracy": 0.4,
                "base_ece": 0.4,
                "ece": 0.1,
                "base_dates": 0.5,
                "final_dates": 0.5,
                "auroc": {"trained": 0.75, "base-reader": 0.5, "stage1-reader": 0.5},
                "g5b": 0.25,
                "ci": [0.1, 0.3],
                "prediction_sha256": hashes,
                "numerical_gates": dict.fromkeys(("G1", "G2", "G3", "G4", "G5a", "G5b", "G6"), True),
            }
            scores = job / "full/result.json"
            template = checkout / release_result.YAML
            before = template.read_bytes()
            scores.write_text(json.dumps(result | {"ece": 0.21}))
            rejected = invoke("fill")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Numerical gate failure", rejected.stderr)
            self.assertEqual(template.read_bytes(), before)

            scores.write_text(json.dumps(result))
            filled = invoke("fill")
            self.assertEqual(filled.returncode, 0, filled.stderr)
            self.assertEqual(yaml.safe_load(template.read_text())["result"]["value"], 0.1)
            records = checkout / release_result.RECORDS
            shutil.copytree(job, records)
            verified = invoke("verify")
            self.assertEqual(verified.returncode, 0, verified.stderr)

            (records / "receipt.json").write_text("{}")
            rejected = invoke("verify")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Unexpected file content", rejected.stderr)
            shutil.copyfile(receipt, records / "receipt.json")
            (checkout / "unlisted-file").touch()
            rejected = invoke("verify")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Release path mismatch", rejected.stderr)
