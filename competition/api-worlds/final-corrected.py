"""Score the fixed base, previous and corrected adapters in one invocation."""

import argparse
import contextlib
import json
import os
from pathlib import Path

from controls import qa_populations
from evaluate import adapter_path, load_base, score_fresh_seed, write_records
from fresh import generate_fresh
from native import declarations, prompt
from pilot import render
from smoke import MODEL, REVISION


def main():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")
    from peft import PeftConfig, PeftModel
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("previous")
    p.add_argument("corrected")
    p.add_argument("--cpu-proof", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        raise FileExistsError("Choose an empty directory for the final evaluation")
    protocol = json.loads((Path(__file__).resolve().parents[1] / "artifacts/corrected-protocol.json").read_text())
    prior, last = map(adapter_path, [args.previous, args.corrected])
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False, padding_side="left")
    groups = qa_populations(corrected=True)
    if args.cpu_proof:
        for directory in (prior, last):
            assert PeftConfig.from_pretrained(directory).peft_type == "LORA"
        dev = generate_fresh(200)
        assert "<|tool>declaration:" in render(tok, prompt(dev), declarations(dev))
        assert all(len(items) == 96 for items in groups.values())
        write_records(args.out, "proof", [{"development_fixture": 200, "adapters": 2, "qa_items": 192}])
        return
    model = PeftModel.from_pretrained(load_base(), prior, adapter_name="previous").eval()
    model.load_adapter(last, adapter_name="corrected")
    for block, seed in enumerate(protocol["seeds"]):
        items = [(i, generate_fresh(i)) for i in range(200 * seed, 200 * seed + 200)]
        for arm in ("base", "previous", "corrected"):
            if arm != "base":
                model.set_adapter(arm)
            model.eval()
            out = args.out / arm / str(seed)
            out.mkdir(parents=True)
            with model.disable_adapter() if arm == "base" else contextlib.nullcontext():
                score_fresh_seed(model, tok, items, groups, seed, out, control_block=block)


if __name__ == "__main__":
    main()
