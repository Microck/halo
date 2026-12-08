"""Lazy dispatch for the installed native text encoders.

Small tokenizer settings choose a candidate; each loader still verifies the
complete serialized tokenizer before exposing its native implementation.
Single-model overlays may omit the other encoders entirely.
"""

import importlib
import json
from pathlib import Path


_PACKAGE = "halo.data.preprocessed"
_BACKENDS = {
    "tekken": ("PackedTekken", "try_tekken"),
    "inkling": ("PackedInkling", "try_inkling"),
    "muse_bpe": ("PackedMuseBPE", "try_muse_bpe"),
    "harmony_bpe": ("PackedHarmonyBPE", "try_harmony_bpe"),
    "gemma": ("PackedGemma", "try_gemma"),
}


def _candidate(settings):
    kind = settings.get("tokenizer_class")
    if kind == "GemmaTokenizer":
        return "gemma"
    if kind == "TokenizersBackend":
        return "muse_bpe" if settings.get("processor_class") == "MuseGlimmerProcessor" else "tekken"
    if kind == "PreTrainedTokenizerFast":
        if settings.get("fix_mistral_regex") is False:
            return "inkling"
        # Nemotron 3.5 keeps Tekken's <s> BOS in a PreTrainedTokenizerFast envelope.
        return "tekken" if settings.get("bos_token") == "<s>" else "harmony_bpe"
    return None


def load_native_tokenizer(config, load_hf):
    """Start at most one supported loader, or let the caller construct HF."""
    if (
        config.mode != "text"
        or config.tokenizer_backend != "hf"
        or not config.pack_sequences
        or config.trust_remote_code
    ):
        return None
    path = Path(config.model_name_or_path)
    if not (path / "tokenizer.json").is_file():
        return None
    try:
        settings = json.loads((path / "tokenizer_config.json").read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(settings, dict):
        return None
    name = _candidate(settings)
    if name is None:
        return None
    module_name = f"{_PACKAGE}.{name}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        return None
    return getattr(module, _BACKENDS[name][0]).from_config(config, load_hf)


def native_encoder(tokenizer):
    """Return a packed wrapper's encoder without touching its lazy HF API."""
    for cls in type(tokenizer).__mro__:
        name = cls.__module__.removeprefix(f"{_PACKAGE}.")
        backend = _BACKENDS.get(name)
        if backend is None or cls.__name__ != backend[0] or cls.__module__ != f"{_PACKAGE}.{name}":
            continue
        module = importlib.import_module(cls.__module__)
        if cls is getattr(module, backend[0]):
            return getattr(module, backend[1])
    return None
