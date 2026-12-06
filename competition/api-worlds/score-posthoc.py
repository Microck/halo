"""Regrade the post hoc predictions against their pinned public items. The policy verdict is separate."""

import argparse
import gzip
import json
import runpy
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

SOURCE = Path(__file__).resolve().parent
control = runpy.run_path(str(SOURCE / "posthoc-controls.py"))
compare = runpy.run_path(str(SOURCE / "score-final.py"))["compare"]


def summarize(archive):
    protocol = json.loads(control["PROTOCOL"].read_text())
    rows = {}
    with gzip.open(archive, "rt") as stream:
        for line in stream:
            prediction = json.loads(line)
            key = (prediction["arm"], prediction["area"], prediction["index"])
            assert key not in rows
            rows[key] = prediction
    results = {}
    for area, (repo, rev, file, _) in control["SOURCES"].items():
        items = control["select"](area, hf_hub_download(repo, file, revision=rev, repo_type="dataset", token=False))
        assert control["digest"](items) == protocol["items"][area]["sha256"]
        arms = {}
        for arm in ("base", "corrected"):
            grades = {}
            for item in items:
                i = item["index"]
                row = rows.pop((arm, area, i))
                correct = control["grade"](area, row["answer"], item["expected"])
                assert correct == row["correct"]
                grades[(0, area, i)] = {"correct": correct}
            arms[arm] = grades
        base, tuned = arms["base"], arms["corrected"]
        results[area] = compare(base, tuned, "correct", base)
        results[area]["gained_indices"] = [k[2] for k in base if tuned[k]["correct"] and not base[k]["correct"]]
        results[area]["lost_indices"] = [k[2] for k in base if base[k]["correct"] and not tuned[k]["correct"]]
    assert not rows
    return {"scope": protocol["status"], "areas": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    json.dump(summarize(p.parse_args().archive), sys.stdout, indent=2)
    sys.stdout.write("\n")
