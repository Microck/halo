"""Hosted answers on the 900 test task items, under a spend cap. Ops material.

    python hosted.py nebius|mistral

Each item is sent once at 16,384 max tokens (temperature 0, frontier.py unchanged), questions first, then work orders,
in chunks. Before each chunk, the billed total so far (sum of per-row costs in the output) plus twice the chunk's
expected cost must stay under the stop line, otherwise the run stops and reports what is missing.
"""
import json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = Path(__file__).resolve().parents[5]
V = ROOT / "data/calibrated_cascade/v2"
CFG = {"nebius": dict(model="deepseek-ai/DeepSeek-V4-Pro-0813", price_in="1.32", price_out="3.96", stop=8.95, qa=0.0026, wo=0.0145, workers="8"),
       "mistral": dict(model="mistral-large-2512", price_in="0.7", price_out="2.1", stop=7.95, qa=0.0030, wo=0.0140, workers="1")}  # the account allows 30 requests per minute
provider = sys.argv[1]
cfg = CFG[provider]
out = HERE / f"frontier_{provider}_test.jsonl"
chunks = HERE / "chunks"; chunks.mkdir(exist_ok=True)
items = [json.loads(l) for l in open(V / "qa_test.jsonl")] + [json.loads(l) for f in ("test_orders", "fresh_orders") for l in open(V / f"{f}.jsonl")]
plan = [items[k:k + 100] for k in range(0, 500, 100)] + [items[k:k + 25] for k in range(500, 900, 25)]
env = {**os.environ, "PYTHONPATH": str(ROOT)}
billed = lambda: sum(json.loads(l)["cost"] for l in open(out)) if out.exists() else 0.0
for n, chunk in enumerate(plan):
    expected = sum(cfg["qa"] if it["kind"] == "qa" else cfg["wo"] for it in chunk)
    if billed() + 2 * expected > cfg["stop"]:
        print(f"STOP before chunk {n}: billed {billed():.4f}, chunk expected {expected:.4f}, stop line {cfg['stop']}", flush=True)
        break
    path = chunks / f"{provider}-{n:02d}.jsonl"
    path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in chunk))
    subprocess.run(["python", "-m", "scripts.calibrated_cascade.frontier", "answer", "--provider", provider, "--model", cfg["model"],
                    "--price-in", cfg["price_in"], "--price-out", cfg["price_out"], "--max-tokens", "16384", "--workers", cfg["workers"],
                    "--items", str(path), "--out", str(out)], cwd=env["PYTHONPATH"], env=env, check=True, stdout=subprocess.DEVNULL)
    print(f"chunk {n} done, billed so far {billed():.4f}", flush=True)
rows = [json.loads(l) for l in open(out)] if out.exists() else []
done = {r["id"] for r in rows}
missing = [it["id"] for it in items if it["id"] not in done]
summary = {"provider": provider, "model": cfg["model"], "requests": len(rows), "billed_at_listed_prices": round(billed(), 6),
           "empty_responses": sum(1 for r in rows if not r["response"]), "accuracy": sum(r["correct"] for r in rows) / max(len(rows), 1),
           "missing": missing}
(HERE / f"hosted-{provider}-summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "missing"}), "missing", len(missing))
