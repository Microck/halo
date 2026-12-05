"""Train one calibrated-cascade LoRA stage with Halo on one Modal H100, from a clean committed checkout.

The job runs this repo's committed code, not the Halo copy baked into the image: the caller exports a standalone
clone (``git clone --local --no-hardlinks``) of a clean worktree, it is mounted at ``/stage`` and copied over
``/workspace``, and the run refuses to start unless ``/workspace`` HEAD equals the commit the caller expected, the
base commit is present and ``halo`` imports from ``/workspace``.

Training rows are read from the Modal Volume (``modal volume put ft-mistral-runs train_sft.jsonl /data/``);
checkpoints, logs and timing land on it. Each run does three things in order:

1. trains (``--kind sft`` or ``--kind grpo``) with the stage's recipe;
2. reloads the saved adapter on its base and generates a few tokens, so the checkpoint is known to be usable;
3. with ``--merge``, folds the adapter into its base as ``<run>-merged`` for a later run to start from.

``--base <run>`` starts from ``<run>-merged`` instead of the hub release: Halo has no key that opens a new run on
an existing adapter, so Stage 2 trains a second adapter over the merged Stage 1 weights.

``--overrides "--key=value ..."`` appends trainer arguments to the recipe's. The SFT-only ablation of Stage 2 is
the Stage 1 recipe over the merged Stage 1 weights with Stage 2's epoch count and learning rate:
``--kind sft --base stage1 --data train_ablation_sft.jsonl --overrides "--num_train_epochs=1 --learning_rate=5e-5"``.

    git clone --local --no-hardlinks ~/halo-worktrees/ft-mistral /tmp/stage-ft-mistral
    STAGE=/tmp/stage-ft-mistral modal run scripts/calibrated_cascade/modal_train.py --expected-head <sha> \\
        --base-commit <sha> --kind sft --run-name stage1 --data train_sft.jsonl --merge
    STAGE=/tmp/stage-ft-mistral modal run scripts/calibrated_cascade/modal_train.py --expected-head <sha> \\
        --base-commit <sha> --kind grpo --run-name stage2 --data train_grpo.jsonl --base stage1

``--spawn`` with ``modal run --detach`` starts the job and returns at once, leaving no local client attached.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

STAGE = os.environ.get("STAGE", "/tmp/stage-ft-mistral")
HUB_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
HUB_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
# Per kind: the script, the recipe, and the path the recipe reads its rows from.
KINDS = {
    "sft": ("scripts/training/sft.py", "examples/sft/ministral3/ministral3-8b-calibrated-cascade-lora.yaml",
            "data/calibrated_cascade/train_sft.jsonl"),
    "grpo": ("scripts/training/grpo/offline.py",
             "examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-calibrated-cascade-lora.yaml",
             "data/calibrated_cascade/train_grpo.jsonl"),
}  # fmt: skip
# Loads the base, attaches the adapter and answers one question under the task's system prompt.
RELOAD = """
import sys, torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer
from scripts.calibrated_cascade.common import messages
base, revision, adapter = sys.argv[1], sys.argv[2] or None, sys.argv[3]
tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
model = AutoModelForImageTextToText.from_pretrained(base, revision=revision, dtype=torch.bfloat16).cuda()
model = PeftModel.from_pretrained(model, adapter)
ids = tokenizer.apply_chat_template(messages("Who wrote Les Miserables?"), add_generation_prompt=True,
                                    return_tensors="pt", return_dict=True)["input_ids"].cuda()
out = model.generate(ids, max_new_tokens=24, do_sample=False)
print("reloaded", adapter, repr(tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)))
"""

app = modal.App("ft-mistral-calibrated-cascade")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
    .add_local_dir(STAGE, "/stage", copy=False)
)  # fmt: skip
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.32.0", "transformers==5.19.0", "peft", "huggingface-hub")
    .env({
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/tmp",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    })
    .add_local_dir(STAGE, "/stage", copy=False)
)  # fmt: skip
volume = modal.Volume.from_name("ft-mistral-runs", create_if_missing=True, version=2)
# The container stops at this wall time whatever the run is doing, which caps what one launch can cost.
TIMEOUT_MINUTES = int(os.environ.get("TIMEOUT_MINUTES", "45"))


def _sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True).stdout.strip()


def _logged(cmd: list[str], log_path: Path) -> tuple[int, float]:
    """Run ``cmd`` appending its output to ``log_path``; the exit code and the seconds it took."""
    start = time.time()
    with open(log_path, "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    return code, round(time.time() - start, 1)


@app.function(image=image, gpu="H100", cpu=4, volumes={"/mnt/halo": volume}, timeout=TIMEOUT_MINUTES * 60)
def train(expected_head: str, base_commit: str, kind: str, run_name: str, data: str, base: str = "",
          max_steps: int = 0, merge: bool = False, overrides: str = "") -> dict:  # fmt: skip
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

    script, recipe, rows_path = KINDS[kind]
    Path(rows_path).parent.mkdir(parents=True, exist_ok=True)
    _sh(f"cp /mnt/halo/data/{data} {rows_path}")
    out = f"/mnt/halo/checkpoints/{run_name}"
    base_dir = f"/mnt/halo/checkpoints/{base}-merged" if base else ""
    cmd = ["python", script, recipe, f"--output_dir={out}", "--report_to=none"]
    if base_dir:
        cmd.append(f"--model_name_or_path={base_dir}")
    elif kind == "grpo":
        raise SystemExit("--kind grpo needs --base: Stage 2 trains over the merged Stage 1 weights")
    if max_steps:
        cmd += [f"--max_steps={max_steps}", "--save_strategy=steps", f"--save_steps={max_steps}", "--eval_strategy=no"]
    cmd += overrides.split()
    log_path = Path(f"/mnt/halo/runs/{run_name}.log")
    log_path.write_text("")
    result = {"run_name": run_name, "kind": kind, "head": head, "halo_file": halo_file, "base": base_dir or HUB_MODEL,
              "gpu": _sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
              "rows": data, "rows_sha256": _sha256(rows_path), "command": " ".join(cmd)}  # fmt: skip

    code, result["train_seconds"] = _logged(cmd, log_path)
    if code == 0:
        # Numeric sort: a string sort puts checkpoint-116 before checkpoint-58 and would pick the older one.
        saved = sorted(Path(out).glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
        adapter = next(str(path) for path in [*reversed(saved), Path(out)] if (path / "adapter_config.json").exists())
        result["adapter"] = adapter
        reload = ["python", "-c", RELOAD, base_dir or HUB_MODEL, "" if base_dir else HUB_REVISION, adapter]
        code, result["reload_seconds"] = _logged(reload, log_path)
    if code == 0 and merge:
        merged = f"{out}-merged"
        code, result["merge_seconds"] = _logged(
            ["python", "scripts/after_training/merge_peft_adapters.py", f"--adapter_dir={adapter}",
             f"--output_dir={merged}"], log_path)  # fmt: skip
        result["merged"] = merged
    result["rc"] = code
    result["log_tail"] = log_path.read_text().splitlines()[-40:]
    Path(f"/mnt/halo/runs/{run_name}.json").write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


def _sha256(path: str) -> str:
    return _sh(f"sha256sum {path} | cut -d' ' -f1")


@app.function(image=vllm_image, gpu="H100", cpu=4, volumes={"/mnt/halo": volume}, timeout=TIMEOUT_MINUTES * 60)
def eval_vllm(expected_head: str, run_name: str, items: str, model_run: str = "", seeds: str = "1,2,3",
              samples: int = 1, temperature: float = 0.3, max_tokens: int = 640, no_score: bool = False,
              adapters: str = "") -> dict:  # fmt: skip
    """Serve a merged checkpoint (or the base model) with vLLM and run ``run_eval.py``.

    ``adapters`` (comma-separated runs or adapter directories under ``/mnt/halo/checkpoints``) takes the other
    route of ``run_eval``: the hub release with those adapters merged in order, as its ``--adapters`` does."""
    return _eval(expected_head, run_name, items, model_run, seeds, samples, temperature, max_tokens, no_score,
                 adapters, "vllm")  # fmt: skip


@app.function(image=image, gpu="H100", cpu=4, volumes={"/mnt/halo": volume}, timeout=TIMEOUT_MINUTES * 60)
def eval_hf(expected_head: str, run_name: str, items: str, model_run: str = "", seeds: str = "1,2,3",
            samples: int = 1, temperature: float = 0.3, max_tokens: int = 640, no_score: bool = False,
            adapters: str = "") -> dict:  # fmt: skip
    """``run_eval.py --backend transformers`` on the Halo training image, with nothing installed on top: the
    environment the judges rerun ``eval_command`` in. Takes the hub release plus ``adapters`` only."""
    if model_run:
        raise SystemExit("eval_hf takes --adapters, not a merged checkpoint")
    return _eval(expected_head, run_name, items, model_run, seeds, samples, temperature, max_tokens, no_score,
                 adapters, "transformers")  # fmt: skip


def _eval(expected_head: str, run_name: str, items: str, model_run: str, seeds: str, samples: int,
          temperature: float, max_tokens: int, no_score: bool, adapters: str, backend: str) -> dict:  # fmt: skip
    for sub in ("hf/datasets", "evals", "models"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    _sh("rm -rf /workspace && cp -a /stage /workspace")
    os.chdir("/workspace")
    vllm_python = "python"

    out_dir = Path(f"/mnt/halo/evals/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = f"/mnt/halo/checkpoints/{model_run}-merged" if model_run else "/mnt/halo/models/ministral3-8b-base"
    adapter_dirs = [f"/mnt/halo/checkpoints/{name.strip()}" for name in adapters.split(",") if name.strip()]
    if adapter_dirs:
        model_dir = f"/mnt/halo/models/{run_name}"
    item_paths = [f"/mnt/halo/data/{name.strip()}" for name in items.split(",") if name.strip()]
    seed_list = [s.strip() for s in seeds.split(",") if s.strip()]
    cmd = [
        vllm_python, "-m", "scripts.calibrated_cascade.run_eval",
        "--items", *item_paths,
        "--model-dir", model_dir,
        "--seeds", *seed_list,
        "--samples", str(samples),
        "--temperature", str(temperature),
        "--max-tokens", str(max_tokens),
        "--out", str(out_dir),
        "--backend", backend,
    ]  # fmt: skip
    if no_score:
        cmd.append("--no-score")
    if adapter_dirs:
        cmd += ["--adapters", *adapter_dirs]
    log_path = out_dir / "eval.log"
    log_path.write_text("")
    code, seconds = _logged(cmd, log_path)
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    result = {
        "run_name": run_name,
        "head": expected_head,
        "vllm_python": vllm_python,
        "backend": backend,
        "model_dir": model_dir,
        "items": item_paths,
        "rc": code,
        "eval_seconds": seconds,
        "summary": summary,
        "log_tail": log_path.read_text().splitlines()[-40:],
    }
    (out_dir / "meta.json").write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


@app.local_entrypoint()
def main(expected_head: str, base_commit: str = "", kind: str = "sft", run_name: str = "", data: str = "",
         base: str = "", max_steps: int = 0, merge: bool = False, items: str = "", seeds: str = "1,2,3",
         samples: int = 1, temperature: float = 0.3, max_tokens: int = 640, no_score: bool = False,
         overrides: str = "", adapters: str = "", spawn: bool = False) -> None:  # fmt: skip
    if kind in ("eval", "eval-hf"):
        function, arguments = eval_vllm if kind == "eval" else eval_hf, (expected_head, run_name, items, base, seeds, samples, temperature,
                                          max_tokens, no_score, adapters)  # fmt: skip
    else:
        function, arguments = train, (expected_head, base_commit, kind, run_name, data, base, max_steps, merge,
                                      overrides)  # fmt: skip
    if spawn:
        # With ``modal run --detach`` the job outlives this client: nothing local holds it open or can kill it.
        # Its result lands on the Volume as /runs/<run>.json (training) or /evals/<run>/meta.json (eval).
        print(f"spawned {run_name}: {function.spawn(*arguments).object_id}")  # noqa: T201
        return
    started = time.time()
    result = function.remote(*arguments)
    result["wall_seconds_including_startup"] = round(time.time() - started, 1)
    print(json.dumps(result, indent=2))  # noqa: T201
    if result["rc"] != 0:
        raise SystemExit(result["rc"])
