"""Train the CSV-repair LoRA with Halo on one Modal H100, from a clean committed checkout.

The job runs this repo's committed code, not the Halo 1.3.0 copy baked into the image: the caller exports a
standalone clone (``git clone --local --no-hardlinks``) of a clean worktree, it is mounted at ``/stage`` and copied
over ``/workspace``, and the run refuses to start unless ``/workspace`` HEAD equals the commit the caller expected,
the base commit is present and ``halo`` imports from ``/workspace``. The SFT rows are read from the Modal Volume
(``modal volume put ft-hf-runs train_sft.jsonl /data/train_sft.jsonl``); checkpoints and timing land on the Volume.

    git clone --local --no-hardlinks <your checkout> /tmp/stage-ft-hf
    STAGE=/tmp/stage-ft-hf modal run scripts/csv_repair/modal_sft.py --expected-head <sha> --base-commit <sha> \\
        --run-name stage1 [--max-steps 20]
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

STAGE = os.environ.get("STAGE", "/tmp/stage-ft-hf")
RECIPE = "examples/sft/qwen3/qwen3-4b-csv-repair-lora.yaml"

app = modal.App("ft-hf-csv-repair-sft")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(STAGE, "/stage", copy=False)
)
volume = modal.Volume.from_name("ft-hf-runs", create_if_missing=True, version=2)


def _sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True).stdout.strip()


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def train(expected_head: str, base_commit: str, run_name: str, max_steps: int = 0) -> dict:
    for sub in ("hf/datasets", "checkpoints", "runs"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    # Replace the image's Halo checkout with the staged commit, then prove it is what runs.
    _sh("rm -rf /workspace && cp -a /stage /workspace")
    os.chdir("/workspace")
    head = _sh("git -C /workspace rev-parse HEAD")
    assert head == expected_head, f"/workspace HEAD {head} != expected {expected_head}"
    _sh(f"git -C /workspace cat-file -e {base_commit}^{{commit}}")
    halo_file = _sh("cd /workspace && python -c 'import halo; print(halo.__file__)'")
    assert halo_file.startswith("/workspace/halo/"), halo_file
    gpu = _sh("nvidia-smi --query-gpu=name --format=csv,noheader")
    Path("train").mkdir(parents=True, exist_ok=True)
    _sh("cp /mnt/halo/data/train_sft.jsonl train/train_sft.jsonl")
    rows_sha = _sh("sha256sum train/train_sft.jsonl | cut -d' ' -f1")

    out = f"/mnt/halo/checkpoints/{run_name}"
    cmd = ["python", "scripts/training/sft.py", RECIPE, f"--output_dir={out}", "--report_to=none"]
    if max_steps:
        cmd += [f"--max_steps={max_steps}", "--save_strategy=steps", f"--save_steps={max_steps}", "--eval_strategy=no"]
    start = time.time()
    log_path = Path(f"/mnt/halo/runs/{run_name}.log")
    with open(log_path, "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    train_s = time.time() - start

    # Reload the saved adapter on the base model and generate a few tokens: the checkpoint is usable, and timed.
    reload_s = None
    if rc == 0:
        start = time.time()
        reload = subprocess.run(
            [
                "python",
                "-c",
                (
                    "import glob,torch,sys\n"
                    "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
                    "from peft import PeftModel\n"
                    # Numeric sort: a string sort puts checkpoint-116 before checkpoint-58 and reloads the wrong one.
                    f"cands=sorted(glob.glob('{out}/checkpoint-*'),key=lambda c:int(c.rsplit('-',1)[1]))+['{out}']\n"
                    "path=[c for c in cands if glob.glob(c+'/adapter_config.json')][-1]\n"
                    "tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B-Instruct-2507')\n"
                    "m=AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-4B-Instruct-2507',torch_dtype=torch.bfloat16).cuda()\n"
                    "m=PeftModel.from_pretrained(m,path)\n"
                    "x=tok.apply_chat_template([{'role':'user','content':'hi'}],add_generation_prompt=True,return_tensors='pt',return_dict=True)['input_ids'].cuda()\n"
                    "print('reloaded',path,tok.decode(m.generate(x,max_new_tokens=8)[0][x.shape[1]:]))\n"
                ),
            ],
            capture_output=True,
            text=True,
        )
        reload_s = time.time() - start
        with open(log_path, "a") as log:
            log.write(reload.stdout + reload.stderr)
        if reload.returncode != 0:
            rc = reload.returncode
    result = {
        "run_name": run_name,
        "rc": rc,
        "gpu": gpu,
        "expected_head": expected_head,
        "head": head,
        "halo_file": halo_file,
        "train_rows_sha256": rows_sha,
        "train_seconds": round(train_s, 1),
        "reload_seconds": round(reload_s, 1) if reload_s else None,
        "command": " ".join(cmd),
    }
    Path(f"/mnt/halo/runs/{run_name}.json").write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


@app.local_entrypoint()
def main(expected_head: str, base_commit: str, run_name: str, max_steps: int = 0) -> None:
    started = time.time()
    result = train.remote(expected_head, base_commit, run_name, max_steps)
    result["wall_seconds_including_startup"] = round(time.time() - started, 1)
    print(json.dumps(result, indent=2))
    if result["rc"] != 0:
        raise SystemExit(result["rc"])
