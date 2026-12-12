"""Standalone 3-seed paired evaluation runner for IncidentPatch + general capability controls.

Designed to run inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (or against an
external vLLM OpenAI-compatible server via --api-base). Evaluates base and tuned models
under identical decoding parameters, prompt templates, and token budgets, computing
paired bootstrap 95% confidence intervals across all items and seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from scripts.incident_patch.eval_controls import (
    generate_ifeval_control,
    load_gsm8k_items,
    score_gsm8k,
    score_ifeval_item,
)
from scripts.incident_patch.simulator import SYSTEM_PROMPT, verify_prediction

DEFAULT_BASE_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"


def _query_chat(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    timeout: int = 180,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
        }
    ).encode("utf-8")
    url = f"{api_base.rstrip('/')}/v1/chat/completions"
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            # Reconstruct full raw output so downstream parser handles reasoning + final cleanly
            if reasoning and "<think>" not in content and "</think>" not in content:
                if content:
                    raw = f"<think>\n{reasoning}\n</think>\n{content}"
                else:
                    # Reasoning present but no final content -> truncated inside thinking
                    raw = f"<think>\n{reasoning}"
            else:
                raw = content
            return {
                "raw": raw,
                "content": content,
                "reasoning_chars": len(reasoning),
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage", {}),
            }
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"vLLM request failed after retries: {last_err}")


def _paired_bootstrap_ci(
    base_scores: list[float],
    tuned_scores: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    assert len(base_scores) == len(tuned_scores)
    n = len(base_scores)
    if n == 0:
        return {"delta_pp": 0.0, "ci_lo_pp": 0.0, "ci_hi_pp": 0.0}
    diffs = [(t - b) * 100.0 for b, t in zip(base_scores, tuned_scores)]
    mean_delta = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    return {
        "delta_pp": round(mean_delta, 2),
        "ci_lo_pp": round(boots[int(0.025 * n_boot)], 2),
        "ci_hi_pp": round(boots[int(0.975 * n_boot)], 2),
    }


def _start_vllm(
    model_path: str,
    port: int,
    adapter_path: str | None = None,
    max_model_len: int = 16384,
    gpu_util: float = 0.88,
    log_path: str = "/tmp/vllm_eval.log",
) -> subprocess.Popen:
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_util),
        "--mamba-ssm-cache-dtype",
        "float32",
        "--reasoning-parser",
        "nemotron_v3",
    ]
    if adapter_path:
        cmd.extend(["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"tuned={adapter_path}"])
    print(f"[vLLM] Launching: {' '.join(cmd)}", flush=True)
    logf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    for _ in range(240):
        if proc.poll() is not None:
            logf.flush()
            tail = Path(log_path).read_text()[-2500:]
            raise RuntimeError(f"vLLM exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    print(f"[vLLM] Ready on port {port}", flush=True)
                    return proc
        except Exception:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("Timed out waiting for vLLM health endpoint")


def _stop_vllm(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()


def eval_incident_split(
    api_base: str,
    model_name: str,
    items: list[dict[str, Any]],
    seeds: list[int],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    concurrency: int,
) -> dict[str, Any]:
    """Evaluate one model arm across all items and seeds."""
    tasks = [(idx, seed) for seed in seeds for idx in range(len(items))]
    records: list[dict[str, Any]] = []

    def _run_one(idx: int, seed: int) -> dict[str, Any]:
        it = items[idx]
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": it["prompt"]},
        ]
        res = _query_chat(
            api_base,
            model_name,
            msgs,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
        )
        ver = verify_prediction(it, res["raw"])
        return {
            "id": it["id"],
            "idx": idx,
            "seed": seed,
            "family": it["family"],
            "action_gt": it["ground_truth"]["action"],
            "min_patches": it["ground_truth"]["min_patches"],
            "strict_pass": ver["strict_pass"],
            "parse_ok": ver["parse_ok"],
            "error_type": ver["error_type"],
            "finish_reason": res["finish_reason"],
            "completion_tokens": res["usage"].get("completion_tokens", 0),
        }

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_run_one, idx, seed) for idx, seed in tasks]
        for fut in as_completed(futs):
            records.append(fut.result())
    elapsed = round(time.time() - t0, 1)

    total = len(records)
    n_pass = sum(1 for r in records if r["strict_pass"])
    n_trunc = sum(1 for r in records if r["error_type"] == "truncated_in_thinking" or r["finish_reason"] == "length")
    n_parse_fail = sum(1 for r in records if not r["parse_ok"])
    err_counts = Counter(r["error_type"] for r in records)

    by_seed = {}
    for s in seeds:
        s_recs = [r for r in records if r["seed"] == s]
        by_seed[str(s)] = round(100.0 * sum(1 for r in s_recs if r["strict_pass"]) / max(1, len(s_recs)), 2)

    by_family = {}
    fams = sorted({r["family"] for r in records})
    for fam in fams:
        f_recs = [r for r in records if r["family"] == fam]
        by_family[fam] = {
            "n": len(f_recs),
            "strict_pass_pct": round(100.0 * sum(1 for r in f_recs if r["strict_pass"]) / max(1, len(f_recs)), 2),
        }

    # Per-item average pass rate across seeds (for paired bootstrap CI)
    per_item = []
    by_idx: dict[int, list[float]] = defaultdict(list)
    for r in records:
        by_idx[r["idx"]].append(1.0 if r["strict_pass"] else 0.0)
    for i in range(len(items)):
        vals = by_idx[i]
        per_item.append(sum(vals) / max(1, len(vals)))

    avg_comp_toks = round(sum(r["completion_tokens"] for r in records) / max(1, total), 1)
    return {
        "model": model_name,
        "n_items": len(items),
        "n_calls": total,
        "strict_pass_pct": round(100.0 * n_pass / max(1, total), 2),
        "truncation_pct": round(100.0 * n_trunc / max(1, total), 2),
        "parse_fail_pct": round(100.0 * n_parse_fail / max(1, total), 2),
        "avg_completion_tokens": avg_comp_toks,
        "by_seed": by_seed,
        "by_family": by_family,
        "error_taxonomy": dict(err_counts),
        "per_item_mean": per_item,
        "elapsed_s": elapsed,
    }


def eval_controls(
    api_base: str,
    model_name: str,
    *,
    gsm8k_n: int,
    ifeval_n: int,
    gsm8k_file: str | None = None,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    concurrency: int,
) -> dict[str, Any]:
    """Run GSM8K and deterministic IFEval controls on one model arm."""
    gsm_items = load_gsm8k_items(limit=gsm8k_n, split="test", local_jsonl=gsm8k_file)
    ifeval_items = generate_ifeval_control(count=ifeval_n, seed=2026)

    def _run_gsm(it: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        res = _query_chat(
            api_base,
            model_name,
            it["messages"],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
        )
        sc = score_gsm8k(it["gold"], res["raw"])
        sc["finish_reason"] = res["finish_reason"]
        return it["id"], sc

    def _run_if(it: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        res = _query_chat(
            api_base,
            model_name,
            it["messages"],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
        )
        sc = score_ifeval_item(it, res["raw"])
        sc["finish_reason"] = res["finish_reason"]
        return it["id"], sc

    gsm_res: dict[str, dict[str, Any]] = {}
    if_res: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs_g = [pool.submit(_run_gsm, it) for it in gsm_items]
        futs_i = [pool.submit(_run_if, it) for it in ifeval_items]
        for fut in as_completed(futs_g):
            iid, sc = fut.result()
            gsm_res[iid] = sc
        for fut in as_completed(futs_i):
            iid, sc = fut.result()
            if_res[iid] = sc

    gsm_vec = [1.0 if gsm_res[it["id"]]["correct"] else 0.0 for it in gsm_items]
    if_vec = [1.0 if if_res[it["id"]]["correct"] else 0.0 for it in ifeval_items]
    gsm_trunc = sum(1 for it in gsm_items if gsm_res[it["id"]]["truncated"] or gsm_res[it["id"]]["finish_reason"] == "length")
    if_trunc = sum(1 for it in ifeval_items if if_res[it["id"]]["truncated"] or if_res[it["id"]]["finish_reason"] == "length")

    return {
        "gsm8k": {
            "n": len(gsm_items),
            "accuracy_pct": round(100.0 * sum(gsm_vec) / max(1, len(gsm_vec)), 2),
            "truncation_pct": round(100.0 * gsm_trunc / max(1, len(gsm_items)), 2),
            "per_item": gsm_vec,
        },
        "ifeval_ctrl": {
            "n": len(ifeval_items),
            "accuracy_pct": round(100.0 * sum(if_vec) / max(1, len(if_vec)), 2),
            "truncation_pct": round(100.0 * if_trunc / max(1, len(ifeval_items)), 2),
            "per_item": if_vec,
        },
    }


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired vLLM evaluation for IncidentPatch + general controls.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--tuned-model", default=None, help="Path or HF ID of merged tuned checkpoint.")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter served on same vLLM server.")
    parser.add_argument("--api-base", default=None, help="External vLLM URL (skip launching local vLLM).")
    parser.add_argument("--items", nargs="+", required=True, help="One or more JSONL eval files.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--gsm8k-file", default=None, help="Optional local gsm8k_test_200.jsonl (offline-safe).")
    parser.add_argument("--gsm8k-n", type=int, default=200)
    parser.add_argument("--ifeval-n", type=int, default=120)
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--out", required=True, help="Output directory for JSON report.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = {Path(p).stem: _load_jsonl(p) for p in args.items}

    summary: dict[str, Any] = {
        "base_model": args.base_model,
        "tuned_model": args.tuned_model,
        "adapter": args.adapter,
        "seeds": args.seeds,
        "decoding": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        },
        "splits": {},
        "controls": {},
    }

    # Auto-detect sibling eval/gsm8k_test_200.jsonl if --gsm8k-file not passed
    gsm8k_file = args.gsm8k_file
    if gsm8k_file is None and args.items:
        cand = Path(args.items[0]).parent / "gsm8k_test_200.jsonl"
        if cand.exists():
            gsm8k_file = str(cand)

    proc_base = None
    proc_tuned = None
    try:
        if args.api_base:
            base_api = args.api_base
            base_id = args.base_model
            tuned_api = args.api_base
            tuned_id = "tuned" if args.adapter else args.tuned_model
        elif args.adapter:
            proc_base = _start_vllm(args.base_model, args.port, adapter_path=args.adapter, log_path=str(out_dir / "vllm_shared.log"))
            base_api = f"http://127.0.0.1:{args.port}"
            base_id = args.base_model
            tuned_api = base_api
            tuned_id = "tuned"
        else:
            proc_base = _start_vllm(args.base_model, args.port, log_path=str(out_dir / "vllm_base.log"))
            base_api = f"http://127.0.0.1:{args.port}"
            base_id = args.base_model
            tuned_api = None
            tuned_id = None

        # Evaluate BASE across all requested splits + controls
        for name, items in datasets.items():
            print(f"[EVAL] BASE on {name} ({len(items)} items x {len(args.seeds)} seeds)...", flush=True)
            res_b = eval_incident_split(
                base_api,
                base_id,
                items,
                args.seeds,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
            )
            summary["splits"][name] = {"base": res_b}
            print(
                f"  -> BASE {name}: {res_b['strict_pass_pct']}% (trunc={res_b['truncation_pct']}%, "
                f"parse_fail={res_b['parse_fail_pct']}%, avg_tok={res_b['avg_completion_tokens']})",
                flush=True,
            )

        if args.controls:
            print(f"[EVAL] BASE controls (GSM8K={args.gsm8k_n}, IFEval={args.ifeval_n})...", flush=True)
            summary["controls"]["base"] = eval_controls(
                base_api,
                base_id,
                gsm8k_n=args.gsm8k_n,
                ifeval_n=args.ifeval_n,
                gsm8k_file=gsm8k_file,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                seed=args.seeds[0],
                concurrency=args.concurrency,
            )
            print(
                f"  -> BASE controls: GSM8K={summary['controls']['base']['gsm8k']['accuracy_pct']}% "
                f"(trunc={summary['controls']['base']['gsm8k']['truncation_pct']}%), "
                f"IFEval={summary['controls']['base']['ifeval_ctrl']['accuracy_pct']}%",
                flush=True,
            )

        # Evaluate TUNED if provided
        if args.adapter or args.tuned_model:
            if not args.api_base and not args.adapter and args.tuned_model:
                _stop_vllm(proc_base)
                # Auto-detect sibling eval/gsm8k_test_200.jsonl if --gsm8k-file not passed
    gsm8k_file = args.gsm8k_file
    if gsm8k_file is None and args.items:
        cand = Path(args.items[0]).parent / "gsm8k_test_200.jsonl"
        if cand.exists():
            gsm8k_file = str(cand)

    proc_base = None
                proc_tuned = _start_vllm(args.tuned_model, args.port, log_path=str(out_dir / "vllm_tuned.log"))
                tuned_api = f"http://127.0.0.1:{args.port}"
                tuned_id = args.tuned_model

            assert tuned_api is not None and tuned_id is not None
            for name, items in datasets.items():
                print(f"[EVAL] TUNED on {name} ({len(items)} items x {len(args.seeds)} seeds)...", flush=True)
                res_t = eval_incident_split(
                    tuned_api,
                    tuned_id,
                    items,
                    args.seeds,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    concurrency=args.concurrency,
                )
                ci = _paired_bootstrap_ci(
                    summary["splits"][name]["base"]["per_item_mean"],
                    res_t["per_item_mean"],
                )
                summary["splits"][name]["tuned"] = res_t
                summary["splits"][name]["paired_delta"] = ci
                print(
                    f"  -> TUNED {name}: {res_t['strict_pass_pct']}% "
                    f"(delta {ci['delta_pp']:+.2f}pp, 95% CI [{ci['ci_lo_pp']:+.2f}, {ci['ci_hi_pp']:+.2f}], "
                    f"trunc={res_t['truncation_pct']}%)",
                    flush=True,
                )

            if args.controls:
                print(f"[EVAL] TUNED controls (GSM8K={args.gsm8k_n}, IFEval={args.ifeval_n})...", flush=True)
                ctrl_t = eval_controls(
                    tuned_api,
                    tuned_id,
                    gsm8k_n=args.gsm8k_n,
                    ifeval_n=args.ifeval_n,
                    gsm8k_file=gsm8k_file,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    seed=args.seeds[0],
                    concurrency=args.concurrency,
                )
                summary["controls"]["tuned"] = ctrl_t
                summary["controls"]["paired_delta"] = {
                    "gsm8k": _paired_bootstrap_ci(
                        summary["controls"]["base"]["gsm8k"]["per_item"],
                        ctrl_t["gsm8k"]["per_item"],
                    ),
                    "ifeval_ctrl": _paired_bootstrap_ci(
                        summary["controls"]["base"]["ifeval_ctrl"]["per_item"],
                        ctrl_t["ifeval_ctrl"]["per_item"],
                    ),
                }
                print(
                    f"  -> TUNED controls: GSM8K={ctrl_t['gsm8k']['accuracy_pct']}% "
                    f"(delta {summary['controls']['paired_delta']['gsm8k']['delta_pp']:+.2f}pp), "
                    f"IFEval={ctrl_t['ifeval_ctrl']['accuracy_pct']}% "
                    f"(delta {summary['controls']['paired_delta']['ifeval_ctrl']['delta_pp']:+.2f}pp)",
                    flush=True,
                )
    finally:
        _stop_vllm(proc_base)
        _stop_vllm(proc_tuned)

    # Strip per_item arrays from compact report while saving full details separately
    full_path = out_dir / "eval_full.json"
    full_path.write_text(json.dumps(summary, indent=2))

    compact = json.loads(json.dumps(summary))
    for sp in compact["splits"].values():
        for arm in ("base", "tuned"):
            if arm in sp:
                sp[arm].pop("per_item_mean", None)
    for arm in ("base", "tuned"):
        if arm in compact["controls"]:
            compact["controls"][arm]["gsm8k"].pop("per_item", None)
            compact["controls"][arm]["ifeval_ctrl"].pop("per_item", None)
    compact_path = out_dir / "eval_summary.json"
    compact_path.write_text(json.dumps(compact, indent=2))
    print(f"[DONE] Saved summary to {compact_path}", flush=True)


if __name__ == "__main__":
    main()
