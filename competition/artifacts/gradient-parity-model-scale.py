"""Step-1 gradient diagnostic for the opt-meta fused Muse Glimmer kernels, one shape per process.

Runs the kit row's own sft.py config for len(VARIANTS) steps. Every step trains the first batch again from the same
starting adapter and the same RNG state, under one variant: fused bf16, stock bf16 (the fused classes swapped back),
or an fp32 reference (stock classes, fp32 activations and LoRA weights, linears in fp32 with TF32 off, the bf16
weights upcast on the fly). The fp32 reference keeps the attention core on the row's flash-attention kernel in bf16,
since FA3 has no fp32 path; that is stated in the result. Each variant runs with LoRA dropout on (the row's 0.05)
and off. Gradients are captured before the optimizer, the grads are then dropped so no update happens, and clipping is
disabled with max_grad_norm=1e9 so the captured grads are the raw ones.

usage: python competition/artifacts/gradient-parity-model-scale.py CONFIG OUT_JSON   (from the checkout root, PYTHONPATH=checkout)
       python competition/artifacts/gradient-parity-model-scale.py --check CONFIG   (imports and wiring only, no model)
"""

import contextlib
import hashlib
import importlib.util
import json
import re
import sys
import time

import torch
import torch.nn.functional as F

REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
VARIANTS = [
    ("fused", True),
    ("stock", True),
    ("fused", False),
    ("stock", False),
    ("fp32", False),
    ("fp32", True),
]
LAYER = re.compile(r"layers\.(\d+)\.")
PROJ = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.")


def load_sft():
    spec = importlib.util.spec_from_file_location("halo_sft_script", "scripts/training/sft.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("main", "run_trainer", "with_distributed_teardown"):
        assert hasattr(mod, name), name
    return mod


def clone(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: clone(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(clone(v) for v in value)
    return value


class Modes:
    """Switches the loaded model between the fused, stock and fp32 variants and LoRA dropout on or off."""

    def __init__(self, model):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: PLC0415

        from halo.models.families import muse_glimmer as fam  # noqa: PLC0415

        fused = (fam._FusedGlimmerLayer, fam._FusedGlimmerMLP, fam._FusedQKNorm)
        self.swapped = [(m, type(m)) for m in model.modules() if type(m) in fused]
        self.counts = {c.__name__: sum(type(m) is c for m, _ in self.swapped) for c in fused}
        self.dropouts = [
            d for name, m in model.named_modules() if name.endswith("lora_dropout") for d in m.values()
            if isinstance(d, torch.nn.Dropout)
        ]
        self.drop_p = sorted({d.p for d in self.dropouts})
        self.model = model
        self.attn = ALL_ATTENTION_FUNCTIONS
        self.impl = getattr(model.config.get_text_config(), "_attn_implementation", None)
        self.trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.fp32_undo = []

    def set(self, mode, drop):
        for module, cls in self.swapped:
            module.__class__ = cls if mode == "fused" else cls.__mro__[1]
        for d in self.dropouts:
            d.p = self.drop_p[0] if drop else 0.0
        if mode == "fp32":
            self._fp32_on()

    def _fp32_on(self):
        orig_linear = F.linear

        def linear(x, w, b=None):
            with torch.autocast("cuda", enabled=False):
                return orig_linear(x.float(), w.float(), None if b is None else b.float())

        F.linear = linear
        self.fp32_undo.append(lambda: setattr(F, "linear", orig_linear))
        hook = self.model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.float())
        self.fp32_undo.append(hook.remove)
        if self.impl not in (None, "eager"):
            orig_attn = self.attn[self.impl]

            def attn(module, q, k, v, *args, **kwargs):
                out, weights = orig_attn(module, q.bfloat16(), k.bfloat16(), v.bfloat16(), *args, **kwargs)
                return out.float(), weights

            self.attn[self.impl] = attn
            self.fp32_undo.append(lambda: self.attn.__setitem__(self.impl, orig_attn))
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        self.fp32_undo.append(lambda: torch.set_float32_matmul_precision(precision))
        for _, p in self.trainable:
            p.data = p.data.float()

    def fp32_off(self):
        while self.fp32_undo:
            self.fp32_undo.pop()()


def compare(a, b):
    """Relative L2 of a against reference b, cosine, both norms; globally, per layer and per projection type."""
    groups = {}
    for name in b:
        keys = ["all"]
        if m := LAYER.search(name):
            keys.append(f"layer{int(m.group(1)):02d}")
        if m := PROJ.search(name):
            keys.append(m.group(1))
        x, y = a[name].double(), b[name].double()
        dd, aa, bb, ab = ((x - y) ** 2).sum().item(), (x * x).sum().item(), (y * y).sum().item(), (x * y).sum().item()
        for key in keys:
            g = groups.setdefault(key, [0.0, 0.0, 0.0, 0.0])
            for i, v in enumerate((dd, aa, bb, ab)):
                g[i] += v
    out = {}
    for key, (dd, aa, bb, ab) in sorted(groups.items()):
        out[key] = {
            "rel_l2": dd**0.5 / bb**0.5 if bb else None,
            "cos": ab / (aa**0.5 * bb**0.5) if aa and bb else None,
            "norm": aa**0.5,
            "ref_norm": bb**0.5,
        }
    return out


def install(trainer, out_path, result):
    from transformers import TrainerCallback  # noqa: PLC0415

    model = trainer.model
    modes = Modes(model)
    result.update(
        attn_implementation=modes.impl,
        fused_modules=modes.counts,
        lora_dropout_p=modes.drop_p,
        trainable_tensors=len(modes.trainable),
        trainable_params=sum(p.numel() for _, p in modes.trainable),
        variants=[f"{m}-{'drop' if d else 'nodrop'}" for m, d in VARIANTS],
    )
    assert len(modes.drop_p) == 1 and modes.drop_p[0] > 0, modes.drop_p
    assert all(modes.counts.values()), modes.counts
    state = {"rng": None, "snap": None, "batch": None, "grads": {}, "steps": [], "oom": set()}

    orig_step = trainer.training_step

    def training_step(model_, inputs, num_items_in_batch=None):
        k = trainer.state.global_step
        if state["batch"] is None:
            state["batch"] = (clone(inputs), num_items_in_batch)
            ids = inputs["input_ids"]
            result["batch"] = {
                "input_ids_shape": list(ids.shape),
                "input_ids_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                "num_items_in_batch": None if num_items_in_batch is None else int(num_items_in_batch),
            }
        batch, n_items = state["batch"]
        started = time.monotonic()
        try:
            loss = orig_step(model_, clone(batch), n_items)
        except torch.OutOfMemoryError as error:
            state["oom"].add(k)
            for _, p in modes.trainable:
                p.grad = None
            torch.cuda.empty_cache()
            print(f"DIAG variant {k} OOM: {str(error)[:200]}", flush=True)  # noqa: T201
            return torch.zeros((), device=batch["input_ids"].device)
        torch.cuda.synchronize()
        state["steps"].append(
            {
                "step": k,
                "variant": result["variants"][k],
                "loss": float(loss.detach().float()),
                "seconds": round(time.monotonic() - started, 2),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "autocast_in_forward": state.get("autocast"),
            }
        )
        torch.cuda.reset_peak_memory_stats()
        return loss

    trainer.training_step = training_step

    def record_autocast(module, args, kwargs):
        state["autocast"] = torch.is_autocast_enabled("cuda")

    model.register_forward_pre_hook(record_autocast, with_kwargs=True)

    class Diag(TrainerCallback):
        def on_step_begin(self, args, st, control, **kwargs):
            k = st.global_step
            if k == 0:
                state["rng"] = (torch.get_rng_state(), torch.cuda.get_rng_state())
                state["snap"] = {n: p.data.detach().clone() for n, p in modes.trainable}
            else:
                torch.set_rng_state(state["rng"][0])
                torch.cuda.set_rng_state(state["rng"][1])
                for n, p in modes.trainable:
                    p.data = state["snap"][n].clone()
            modes.set(*VARIANTS[k])
            print(f"DIAG step {k} variant {result['variants'][k]}", flush=True)  # noqa: T201

        def on_pre_optimizer_step(self, args, st, control, **kwargs):
            k = st.global_step
            name = result["variants"][k]
            if k not in state["oom"]:
                grads, sq, missing = {}, 0.0, 0
                for n, p in modes.trainable:
                    if p.grad is None:
                        missing += 1
                        continue
                    g = p.grad.detach().float()
                    sq += (g.double() ** 2).sum().item()
                    grads[n] = g.cpu()
                assert missing == 0, f"{name}: {missing} trainable tensors without grad"
                state["grads"][name] = grads
                state["steps"][-1]["grad_norm"] = sq**0.5
                state["steps"][-1]["grad_dtype"] = str(next(iter(modes.trainable))[1].grad.dtype)
            modes.fp32_off()
            for n, p in modes.trainable:
                p.grad = None
                p.data = state["snap"][n].clone()

        def on_log(self, args, st, control, logs=None, **kwargs):
            if logs and state["steps"]:
                state["steps"][-1].setdefault("logged", {}).update(
                    {k: logs[k] for k in ("loss", "grad_norm") if k in logs}
                )

    trainer.add_callback(Diag())

    def finish():
        g = state["grads"]
        result["steps"] = state["steps"]
        result["oom"] = sorted(result["variants"][k] for k in state["oom"])
        result["captured"] = sorted(g)
        if not g:
            with open(out_path, "w") as f:
                json.dump(result, f, indent=1)
            return
        a_names = [n for n in next(iter(g.values())) if "lora_A" in n]
        result["lora_A_grad_norm"] = {v: sum(float(x[n].double().norm() ** 2) for n in a_names) ** 0.5 for v, x in g.items()}
        pairs = {}
        for drop in ("drop", "nodrop"):
            ref = f"fp32-{drop}"
            for mode in ("fused", "stock"):
                if ref in g:
                    pairs[f"{mode}-{drop}_vs_{ref}"] = (f"{mode}-{drop}", ref)
            pairs[f"fused-{drop}_vs_stock-{drop}"] = (f"fused-{drop}", f"stock-{drop}")
        for mode in ("fused", "stock", "fp32"):
            if f"{mode}-drop" in g and f"{mode}-nodrop" in g:
                pairs[f"{mode}-drop_vs_{mode}-nodrop"] = (f"{mode}-drop", f"{mode}-nodrop")
        result["comparisons"] = {key: compare(g[a], g[b]) for key, (a, b) in pairs.items() if a in g and b in g}
        with open(out_path, "w") as f:
            json.dump(result, f, indent=1)
        print("DIAG wrote", out_path, flush=True)  # noqa: T201

    return finish


def main():
    if sys.argv[1] == "--check":
        cfg = sys.argv[2]
        mod = load_sft()
        from transformers import TrainerCallback  # noqa: F401, PLC0415
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: F401, PLC0415

        from halo.models.families import muse_glimmer as fam  # noqa: PLC0415

        for cls in (fam._FusedGlimmerLayer, fam._FusedGlimmerMLP, fam._FusedQKNorm):
            assert cls.__mro__[1].__module__.startswith("transformers.models.muse_glimmer"), cls
        assert callable(torch.get_float32_matmul_precision)
        with open(cfg) as f:
            text = f.read()
        assert "${" not in text and "max_steps: 6" in text, cfg
        print("CHECK ok", mod.__name__, len(text), flush=True)  # noqa: T201
        return
    cfg, out_path = sys.argv[1], sys.argv[2]
    mod = load_sft()
    result = {"config": cfg, "started": time.time()}
    orig_run_trainer = mod.run_trainer

    def run_trainer(trainer, context, **kwargs):
        finish = install(trainer, out_path, result)
        try:
            orig_run_trainer(trainer, context, **kwargs)
        except BaseException as error:
            result["error"] = repr(error)[:2000]
            raise
        finally:
            finish()

    mod.run_trainer = run_trainer
    sys.argv = ["sft.py", cfg, f"--model_revision={REVISION}", "--max_grad_norm=1e9"]
    mod.with_distributed_teardown(mod.main)()


if __name__ == "__main__":
    with contextlib.suppress(BrokenPipeError):
        main()
