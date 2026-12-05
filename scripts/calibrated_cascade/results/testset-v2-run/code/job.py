"""Runs inside one HF Jobs container (Halo hopper image). Ops material: never committed to halo-private.

Environment: RUNS_REPO (private dataset repo), SRC_REV (its revision holding src/<stage>), STAGE, EXPECTED_HEAD.
src/<stage>/ holds code.tar (git archive of EXPECTED_HEAD), data/* (copied to /workspace/data/calibrated_cascade/)
and plan.json, a list of {"name", "cmd"} steps run in order with bash in /workspace. After every step the
out/ directory is uploaded to runs/<stage>/ so a timeout loses at most the running step.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

api = HfApi()
runs, stage, head = os.environ["RUNS_REPO"], os.environ["STAGE"], os.environ["EXPECTED_HEAD"]
assert api.dataset_info(runs).private, "runs repo must be private"
src = Path(snapshot_download(runs, repo_type="dataset", revision=os.environ["SRC_REV"], allow_patterns=[f"src/{stage}/*", f"src/{stage}/**"])) / "src" / stage
out = Path("/tmp/out")
out.mkdir()
started = time.time()
timing = {}


def upload(note: str) -> None:
    (out / "timing.json").write_text(json.dumps({"note": note, "seconds": round(time.time() - started), "steps": timing}, indent=1))
    for attempt in range(3):
        try:
            api.upload_folder(folder_path=str(out), path_in_repo=f"runs/{stage}", repo_id=runs, repo_type="dataset",
                              ignore_patterns=["**/model/**", "**/*.safetensors.tmp"])
            return
        except Exception as error:  # noqa: BLE001 - keep the job alive through a transient hub error
            print("upload failed", attempt, error, flush=True)
            time.sleep(10)


# The committed code replaces the image's Halo checkout, and halo must import from it.
for entry in Path("/workspace").iterdir():
    shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
with tarfile.open(src / "code.tar") as tar:
    tar.extractall("/workspace")
(Path("/workspace") / "COMMIT").write_text(head)
data_dir = Path("/workspace/data/calibrated_cascade")
data_dir.mkdir(parents=True, exist_ok=True)
for path in (src / "data").iterdir():
    shutil.copy(path, data_dir / path.name)
check = subprocess.run([sys.executable, "-c", "import halo; print(halo.__file__)"], cwd="/workspace", capture_output=True, text=True)
assert check.stdout.strip().startswith("/workspace/halo/"), check.stdout + check.stderr
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
(out / "env.json").write_text(json.dumps({"head": head, "halo": check.stdout.strip(), "gpu": gpu, "python": sys.version}, indent=1))

env = dict(os.environ, PYTHONPATH="/workspace", TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", OUT=str(out))
code = 0
for step in json.loads((src / "plan.json").read_text()):
    t0 = time.time()
    print(time.strftime("%H:%M:%S"), "step", step["name"], flush=True)
    with open(out / f"{step['name']}.log", "w") as log:
        code = subprocess.run(["bash", "-c", step["cmd"]], cwd="/workspace", env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    timing[step["name"]] = {"seconds": round(time.time() - t0), "rc": code}
    print(time.strftime("%H:%M:%S"), "step", step["name"], "rc", code, round(time.time() - t0), "s", flush=True)
    upload(f"after {step['name']}")
    if code:
        break
upload("done" if code == 0 else "failed")
sys.exit(code)
