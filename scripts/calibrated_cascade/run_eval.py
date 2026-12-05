"""One command that scores the base model or a tuned one on the calibrated-cascade task over several seeds.

    python -m scripts.calibrated_cascade.run_eval --items eval_items.jsonl --seeds 1 2 3 --out results/base
    python -m scripts.calibrated_cascade.run_eval --items eval_items.jsonl --seeds 1 2 3 --out results/tuned \\
        --adapters <stage 1 adapter> <stage 2 adapter>

An adapter is a local directory or ``<hub repo>:<subfolder>``, for example ``user/repo:stage1``.

Every arm goes through the same steps, so base and tuned differ in weights only:

1. The base model is loaded in transformers and each adapter is merged into it in order (none for the base).
2. Prompts are rendered here with the model's own chat template as token ids, so the ids are the ones training
   saw. Every prompt carries an explicit system message.
3. Responses are sampled at ``temperature`` 0.3, top-p 1, no top-k, up to ``--max-tokens`` new tokens.
4. Each response is graded by the verifier and the metrics are written to ``<out>/summary.json``.

Two backends sample step 3. ``--backend transformers`` (the default) calls ``generate`` on the merged model in
batches of prompts of similar length; it needs only ``torch``, ``transformers`` and ``peft``, which the Halo
training image has, and one GPU with 24 GB or more. Each batch draws from a generator seeded by the eval seed and
the batch's item ids, so a rerun with the same ``--batch-size`` reproduces it. ``--backend vllm`` saves the merged
model as an HF-format directory, serves it with vLLM (``--config-format hf``) and sends token ids to the
completions route with a per-item seed; it is faster but needs ``vllm`` installed, and its samples differ from the
transformers backend's. ``--samples K`` draws K responses per prompt (Stage 2 rollouts).

``--check-adapter`` (transformers only) adds Pass 2 of the check turn (``check.py``): the check adapter is attached
to the merged model and disabled while Pass 1 samples, so the answers are those of the merged adapters alone. Each
task answer is then read once more with the adapter on, the stated confidence is replaced by
P(yes) / (P(yes) + P(no)) rounded to two decimals in both the response and the graded row, and the unrounded value
is kept as ``p_yes``. Control prompts get Pass 1 only.

    python -m scripts.calibrated_cascade.run_eval --items eval_items.jsonl controls.jsonl --seeds 1 2 3 \
        --adapters user/repo:stage1 --check-adapter user/repo:check --out results/final
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.calibrated_cascade import build_data, check, controls, metrics
from scripts.calibrated_cascade.common import (
    BASE_MODEL,
    BASE_REVISION,
    SYSTEM_PROMPT,
    read_jsonl,
    set_confidence,
    write_jsonl,
)

SERVED_NAME = "policy"
# Files a served directory needs beside the weights and config that ``save_pretrained`` writes. ``params.json``
# and ``tekken.json`` stay out: with them vLLM would take the Mistral-format route and look for other weights.
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
                   "preprocessor_config.json", "processor_config.json", "generation_config.json"]  # fmt: skip


def adapter_dir(adapter: str) -> str:
    """The local directory of an adapter given as a path or as ``<hub repo>:<subfolder>``."""
    if Path(adapter).is_dir() or ":" not in adapter:
        return adapter
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    repo, subfolder = adapter.split(":", 1)
    return str(Path(snapshot_download(repo, allow_patterns=[f"{subfolder}/*"])) / subfolder)


def merged_model(adapters: list[str], revision: str):
    """The base model in bfloat16 with ``adapters`` merged in, in order."""
    import torch  # noqa: PLC0415 - heavy imports only where a GPU box runs this
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText  # noqa: PLC0415

    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=revision, dtype=torch.bfloat16)
    for adapter in adapters:
        model = PeftModel.from_pretrained(model, adapter_dir(adapter)).merge_and_unload()
    return model


def materialize(adapters: list[str], out_dir: Path, revision: str) -> None:
    """Write the base model with ``adapters`` merged in, in order, as an HF-format directory vLLM can serve."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    if (out_dir / "config.json").exists():
        return
    if not adapters:
        snapshot_download(
            BASE_MODEL,
            revision=revision,
            ignore_patterns=["consolidated*", "params.json", "tekken.json", "original/*"],
            local_dir=out_dir,
        )
        (out_dir / "merged_adapters.json").write_text(json.dumps({"base": BASE_MODEL, "adapters": []}))
        return
    merged_model(adapters, revision).save_pretrained(out_dir)
    snapshot_download(BASE_MODEL, revision=revision, allow_patterns=TOKENIZER_FILES, local_dir=out_dir)
    (out_dir / "merged_adapters.json").write_text(json.dumps({"base": BASE_MODEL, "adapters": adapters}))


def serve(model_dir: Path, port: int, log_path: Path) -> subprocess.Popen:
    """Start vLLM on ``model_dir`` and wait until it answers."""
    command = ["vllm", "serve", str(model_dir), "--served-model-name", SERVED_NAME, "--port", str(port),
               "--config-format", "hf", "--tokenizer-mode", "hf", "--max-model-len", "8192",
               "--gpu-memory-utilization", "0.90", "--seed", "0"]  # fmt: skip
    print("server:", " ".join(command), flush=True)  # noqa: T201
    process = subprocess.Popen(command, stdout=open(log_path, "w"), stderr=subprocess.STDOUT,  # noqa: SIM115
                               env={**os.environ, "VLLM_LOGGING_LEVEL": "WARNING"})  # fmt: skip
    deadline = time.time() + 1800
    while time.time() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"vllm exited with {process.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5):  # noqa: S310
                return process
        except OSError:
            time.sleep(5)
    process.terminate()
    raise SystemExit("vllm did not come up in 30 minutes")


def render_ids(tokenizer, item: dict) -> list[int]:
    """The prompt token ids of an item: its system message (the task's fixed one unless the item brings its own),
    the user text and the assistant marker."""
    conversation = [{"role": "system", "content": item.get("system", SYSTEM_PROMPT)},
                    {"role": "user", "content": item["text"]}]  # fmt: skip
    encoded = tokenizer.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True)
    return list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)


def check_render(tokenizer) -> str:
    """Refuse a template that adds its own system prompt, and return a digest of a probe render for parity checks."""
    ids = render_ids(tokenizer, {"text": "probe"})
    text = tokenizer.decode(ids)
    if text.count("[SYSTEM_PROMPT]") != 1 or SYSTEM_PROMPT[:60] not in text or not text.rstrip().endswith("[/INST]"):
        raise SystemExit(f"unexpected chat render: {text[:200]!r} ... {text[-80:]!r}")
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def request_seed(seed: int, item_id: str) -> int:
    return int(hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()[:8], 16)


def generate(tokenizer, items: list[dict], seed: int, samples: int, port: int, temperature: float,
             max_tokens: int, workers: int) -> list[dict]:  # fmt: skip
    """``samples`` responses per item from the running server, as rows of ``{id, seed, sample, response}``."""

    def one(item: dict) -> list[dict]:
        body = {"model": SERVED_NAME, "prompt": render_ids(tokenizer, item), "max_tokens": max_tokens,
                "temperature": temperature, "top_p": 1.0, "n": samples, "seed": request_seed(seed, item["id"])}  # fmt: skip
        request = urllib.request.Request(f"http://localhost:{port}/v1/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})  # fmt: skip
        with urllib.request.urlopen(request, timeout=900) as reply:  # noqa: S310
            choices = sorted(json.load(reply)["choices"], key=lambda choice: choice["index"])
        return [{"id": item["id"], "seed": seed, "sample": choice["index"], "response": choice["text"]}
                for choice in choices]  # fmt: skip

    with ThreadPoolExecutor(workers) as pool:
        return [row for rows in pool.map(one, items) for row in rows]


def generate_local(model, tokenizer, items: list[dict], seed: int, samples: int, temperature: float,
                   max_tokens: int, batch_size: int) -> list[dict]:  # fmt: skip
    """``samples`` responses per item from ``model.generate``, as rows of ``{id, seed, sample, response}``.

    Prompts are sorted by length and left-padded in batches, so a batch wastes little on padding."""
    import torch  # noqa: PLC0415

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prompts = sorted(((render_ids(tokenizer, item), item) for item in items), key=lambda pair: len(pair[0]))
    rows = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        width = max(len(ids) for ids, _ in batch)
        input_ids = torch.tensor([[pad_id] * (width - len(ids)) + ids for ids, _ in batch], device=model.device)
        attention = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids, _ in batch], device=model.device)
        generator_seed = request_seed(seed, ",".join(item["id"] for _, item in batch))
        torch.manual_seed(generator_seed)
        with torch.inference_mode():
            output = model.generate(input_ids=input_ids, attention_mask=attention, do_sample=temperature > 0,
                                    temperature=temperature, top_p=1.0, top_k=0, max_new_tokens=max_tokens,
                                    num_return_sequences=samples, pad_token_id=pad_id)  # fmt: skip
        for index, sequence in enumerate(output):
            item = batch[index // samples][1]
            text = tokenizer.decode(sequence[width:], skip_special_tokens=True)
            rows.append({"id": item["id"], "seed": seed, "sample": index % samples, "response": text})
    return rows


def second_pass(model, tokenizer, items: list[dict], rows: list[dict]) -> list[dict]:
    """Pass 2 of the check turn on every task row: ``p_yes`` added and the response's confidence replaced."""
    by_id = {item["id"]: item for item in items}
    task = [index for index, row in enumerate(rows) if by_id[row["id"]]["kind"] != "control"]
    probs = check.p_yes(model, tokenizer, [(by_id[rows[i]["id"]], rows[i]["response"]) for i in task])
    rows = list(rows)
    for index, p in zip(task, probs, strict=True):
        row = rows[index]
        rows[index] = {**row, "pass1_response": row["response"], "p_yes": p,
                       "response": set_confidence(row["response"], p) or row["response"]}  # fmt: skip
    return rows


def score(items: list[dict], rows: list[dict]) -> dict:
    """Metrics of one seed's responses: overall, per kind and split, per language, and the control suites.

    A row that carries ``p_yes`` (Pass 2 of the check turn) is scored with that confidence, rounded to two decimals
    as the response states it, whether or not the response had a JSON line to write it into."""
    by_id = {item["id"]: item for item in items}
    graded = []
    for row in rows:
        item = by_id[row["id"]]
        if item["kind"] == "control":
            verdict = {"correct": controls.grade(item, row["response"]), "confidence": 0.0, "parsed": True}
        else:
            verdict = build_data.grade(item, row["response"])
            if "p_yes" in row:
                verdict = {**verdict, "confidence": round(row["p_yes"], 2)}
        graded.append({**row, **verdict, "kind": item["kind"], "split": item.get("split", ""), "lang": item["lang"],
                       "suite": item.get("suite", "")})  # fmt: skip
    task = [g for g in graded if g["kind"] != "control"]
    groups = {"task": task}
    for g in task:
        groups.setdefault(f"{g['kind']}/{g['split']}", []).append(g)
        groups.setdefault(f"{g['kind']}/{g['split']}/{g['lang']}", []).append(g)
    summary = {name: {**metrics.summarize([g["confidence"] for g in members], [g["correct"] for g in members]),
                      "parsed": sum(g["parsed"] for g in members) / len(members)}
               for name, members in sorted(groups.items()) if members}  # fmt: skip
    suites: dict[str, list[bool]] = {}
    for g in graded:
        if g["kind"] == "control":
            suites.setdefault(f"control/{g['suite']}", []).append(g["correct"])
    summary.update({name: {"n": len(v), "accuracy": sum(v) / len(v)} for name, v in sorted(suites.items())})
    return {"summary": summary, "graded": graded}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--items", nargs="+", required=True, help="item files; gold labels are used when present")
    parser.add_argument("--adapters", nargs="*", default=[],
                        help="LoRA adapters merged in order, each a directory or <hub repo>:<subfolder>; none = base model")  # fmt: skip
    parser.add_argument("--revision", default=BASE_REVISION, help="base model revision")
    parser.add_argument("--model-dir", default="",
                        help="vllm: where the served directory is kept (default <out>/model)")  # fmt: skip
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument("--backend", choices=("transformers", "vllm"), default="transformers")
    parser.add_argument("--batch-size", type=int, default=32, help="prompts per generate call (transformers)")
    parser.add_argument("--workers", type=int, default=64, help="concurrent requests (vllm)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-score", action="store_true", help="write responses only (rollout sampling)")
    parser.add_argument("--check-adapter", default="",
                        help="transformers: add Pass 2 with this check adapter, a directory or <hub repo>:<subfolder>")  # fmt: skip
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer  # noqa: PLC0415

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [item for path in args.items for item in read_jsonl(path)]
    if args.check_adapter and args.backend != "transformers":
        raise SystemExit("--check-adapter runs on the transformers backend only")
    if args.backend == "vllm":
        model_dir = Path(args.model_dir) if args.model_dir else out / "model"
        materialize(args.adapters, model_dir, args.revision)
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        server = serve(model_dir, args.port, out / "vllm.log")

        def sample(seed: int) -> list[dict]:
            return generate(tokenizer, items, seed, args.samples, args.port, args.temperature, args.max_tokens,
                            args.workers)  # fmt: skip
    else:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=args.revision)
        if args.check_adapter:
            model = check.load_reader(args.adapters, args.check_adapter, args.revision)
        else:
            model = merged_model(args.adapters, args.revision).cuda().eval()
        server = None

        def sample(seed: int) -> list[dict]:
            # Pass 1 never sees the check adapter.
            with model.disable_adapter() if args.check_adapter else contextlib.nullcontext():
                rows = generate_local(model, tokenizer, items, seed, args.samples, args.temperature,
                                      args.max_tokens, args.batch_size)  # fmt: skip
            if args.check_adapter:
                rows = second_pass(model, tokenizer, items, rows)
            return rows

    render_digest = check_render(tokenizer)

    report = {"adapters": args.adapters, "backend": args.backend, "seeds": args.seeds,
              "temperature": args.temperature, "render_sha256": render_digest, "per_seed": {}}  # fmt: skip
    try:
        for seed in args.seeds:
            started = time.time()
            rows = sample(seed)
            write_jsonl(out / f"responses-seed{seed}.jsonl", rows)
            if not args.no_score:
                scored = score(items, rows)
                write_jsonl(out / f"graded-seed{seed}.jsonl", scored["graded"])
                report["per_seed"][str(seed)] = scored["summary"]
                report.setdefault("seconds", {})[str(seed)] = round(time.time() - started)
                # A run of control prompts only (the date set) has no task group.
                head = scored["summary"].get("task", {})
                print(json.dumps({"seed": seed, "seconds": round(time.time() - started), **head}), flush=True)  # noqa: T201
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=120)
    if not args.no_score and all("task" in report["per_seed"][str(seed)] for seed in args.seeds):
        task = [report["per_seed"][str(seed)]["task"] for seed in args.seeds]
        report["mean"] = {key: sum(t[key] for t in task) / len(task) for key in ("accuracy", "ece", "brier", "auroc")}
        print(json.dumps(report["mean"]))  # noqa: T201
    (out / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
