"""Encode packed raw-text rows directly between Arrow buffers for the Gemma BPE layout."""

import ctypes as ct
import os
import re
import shutil
import subprocess
import tempfile
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import pyarrow as pa
from datasets import Dataset
from datasets.fingerprint import Hasher


def _compile_library(compiler, source, optimization):
    with tempfile.TemporaryDirectory() as folder:
        shared = Path(folder) / "gemma.so"
        built = subprocess.run(
            [
                compiler,
                optimization,
                *(["-fopenmp"] if source == "gemma-model.c" else []),
                "-pipe",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name(source)),
                "-o",
                str(shared),
            ],
            capture_output=True,
        )
        return ct.CDLL(str(shared)) if built.returncode == 0 else None


class PackedGemma:
    """The serialized fast tokenizer for packed text. Other tokenizer APIs use the original HF implementation."""

    def __init__(self, path, model, load_hf):
        self.name_or_path = str(path)
        self._model = model
        weakref.finalize(self, self._release, model)
        self._load_hf = load_hf
        self._hf = None
        self._lock = threading.Lock()

    @staticmethod
    def _release(future):
        model = future.result()
        if model is not None:
            model[0][0].release_tables()

    @property
    def native(self):
        model = self._model.result()
        return model[0] if model is not None else None

    @property
    def fingerprint(self):
        return self._model.result()[1]

    @property
    def eos_token_id(self):
        model = self._model.result()
        return model[3] if model is not None else self.hf.eos_token_id

    @property
    def hf(self):
        self._model.result()
        with self._lock:
            if self._hf is None:
                self._hf = self._load_hf()
            return self._hf

    def __getattr__(self, name):
        return getattr(self.hf, name)

    def __call__(self, *args, **kwargs):
        return self.hf(*args, **kwargs)

    def __len__(self):
        model = self._model.result()
        return model[2] if model is not None else len(self.hf)

    @classmethod
    def from_config(cls, config, load_hf):
        if (
            config.mode != "text"
            or config.tokenizer_backend != "hf"
            or not config.pack_sequences
            or config.trust_remote_code
            or any(
                getattr(config, key, None) is not None
                for key in ("pad_token", "bos_token", "eos_token", "chat_template")
            )
        ):
            return None
        path = Path(config.model_name_or_path)
        settings_path = path / "tokenizer_config.json"
        if not settings_path.is_file() or not (path / "tokenizer.json").is_file():
            return None
        settings = orjson.loads(settings_path.read_bytes())
        if settings.get("tokenizer_class") != "GemmaTokenizer" or settings.get("backend") != "tokenizers":
            return None
        metadata_keys = {
            "backend",
            "tokenizer_class",
            "model_max_length",
            "padding_side",
            "processor_class",
            "response_schema",
            "response_template",
            "extra_special_tokens",
        }
        if any(key not in metadata_keys and not key.endswith("_token") for key in settings):
            return None
        if any((path / name).exists() for name in ("added_tokens.json", "special_tokens_map.json")):
            return None
        compiler = shutil.which("cc")
        if compiler is None or not hasattr(os, "sched_getaffinity"):
            return None
        # Tokenizer construction and Parquet decoding are independent. Each
        # tokenizer owns its build; the first model consumer waits for all three libraries.
        pool = ThreadPoolExecutor(max_workers=4)
        compile_task = pool.submit(_compile_library, compiler, "gemma-model.c", "-Og")
        parser = pool.submit(_compile_library, compiler, "gemma-json.c", "-O1")
        encoder = pool.submit(_compile_library, compiler, "gemma-native.c", "-O1")
        model = pool.submit(_read_model, path, settings, config.eos_token, compile_task, encoder, parser)
        pool.shutdown(wait=False)
        return cls(path, model, load_hf)


def _read_model(path, settings, configured_eos, compile_task, encoder, parser):
    try:
        return _read_supported_model(path, settings, configured_eos, compile_task, encoder, parser)
    finally:
        compile_task.result()
        encoder.result()
        parser.result()


def _read_supported_model(path, settings, configured_eos, compile_task, encoder, parser):
    state = (path / "tokenizer.json").read_bytes()
    reader = parser.result()
    if reader is None or len(state) > np.iinfo(np.int32).max:
        return None
    ptr = ct.c_void_p
    reader.unpack.argtypes = [ptr, ct.c_int, ct.c_int, ptr, ptr, ptr]
    source = ct.cast(ct.c_char_p(state), ptr).value
    vocab = re.search(rb'"vocab"\s*:\s*\{', state)
    if vocab is None:
        return None
    merges = re.compile(rb'"merges"\s*:\s*\[').search(state, vocab.end())
    if merges is None:
        return None
    vocab_start, merge_start = vocab.end() - 1, merges.end() - 1

    def unpack(start, limit, pairs):
        length = limit - start
        # Decoding cannot expand the JSON byte count. Each string needs two quotes.
        raw = np.empty(length, dtype=np.uint8)
        ends = np.empty(length // 2 + 1, dtype=np.int32)
        used = ct.c_int()
        count = reader.unpack(source + start, length, pairs, raw.ctypes.data, ends.ctypes.data, ct.byref(used))
        return raw, ends, count, start + used.value

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(unpack, vocab_start, merge_start, False)
        pairs, boundaries, parts, merge_end = unpack(merge_start, len(state), True)
        symbols, offsets, total, vocab_end = future.result()
    if min(parts, total) <= 0:
        return None
    metadata = (state[:vocab_start], b"null", state[vocab_end:merge_start], b"null", state[merge_end:])
    lib = compile_task.result()
    if lib is None:
        return None
    try:
        spec = orjson.loads(b"".join(metadata))
    except orjson.JSONDecodeError:
        return None
    model = spec.get("model", {})
    if (
        spec.get("normalizer") != {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        or spec.get("pre_tokenizer")
        != {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False}
        or model.get("type") != "BPE"
        or model.get("dropout")
        or model.get("ignore_merges")
        or not model.get("byte_fallback")
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or spec.get("truncation")
        or spec.get("padding")
    ):
        return None
    added = spec["added_tokens"]
    if model.get("vocab", False) is not None or model.get("merges", False) is not None:
        return None
    if any(
        t["lstrip"]
        or t["rstrip"]
        or t["normalized"]
        or t["single_word"]
        or not t["content"].startswith("<")
        or not t["content"].endswith(">")
        or " " in t["content"]
        or "▁" in t["content"]
        for t in added
    ):
        return None
    known = {t["content"]: t["id"] for t in added}
    tokens = [value for key, value in settings.items() if key.endswith("_token")] + settings.get(
        "extra_special_tokens", []
    )
    if any(not isinstance(value, str) or value not in known for value in tokens):
        return None
    eos = configured_eos or settings["eos_token"]
    if eos not in known:
        return None
    ids = np.asarray(list(known.values()), dtype=np.int32)
    lib.setup.argtypes = [ptr, ptr, ct.c_int, ptr, ptr, ct.c_int, ptr, ct.c_int, ct.c_int]
    if lib.setup(
        symbols.ctypes.data,
        offsets.ctypes.data,
        total,
        pairs.ctypes.data,
        boundaries.ctypes.data,
        parts // 2,
        ids.ctypes.data,
        len(ids),
        min(4, len(os.sched_getaffinity(0))),
    ):
        lib.release_tables()
        return None
    lib.token_id.argtypes = [ct.c_char_p, ct.c_int]
    for token, expected in known.items():
        raw = token.encode()
        if lib.token_id(raw, len(raw)) != expected:
            lib.release_tables()
            return None
    engine = encoder.result()
    if engine is None:
        lib.release_tables()
        return None
    lib.model_address.restype = ptr
    engine.encode_rows.argtypes = [ptr, ptr, ptr, ct.c_int, ptr, ptr, ptr, ct.c_int]
    return (lib, engine, lib.model_address()), Hasher.hash(state), total, known[eos]


def try_gemma(dataset, tokenizer, config):
    if (
        not config.pack_sequences
        or not len(dataset)
        or dataset._indices is not None
        or dataset.format["type"] is not None
        or config.text_field not in dataset.column_names
        or int(os.environ.get("WORLD_SIZE", "1")) != 1
    ):
        return None
    column = dataset.data.column(config.text_field)
    if column.type != pa.string() or column.null_count:
        return None
    native = tokenizer.native
    if native is None:
        return None
    _, engine, model = native
    eos = tokenizer.eos_token_id if config.append_eos else None

    def encode_chunk(chunk):
        _, offsets, raw = chunk.buffers()
        starts = np.frombuffer(offsets, dtype=np.int32, count=len(chunk) + 1, offset=4 * chunk.offset)
        capacity = int(starts[-1]) - int(starts[0]) + len(chunk)
        output = np.empty(capacity, dtype=np.int32)
        boundaries = np.empty(len(chunk) + 1, dtype=np.int32)
        boundaries[0] = 0
        cursor = ct.c_int()
        while cursor.value < len(chunk):
            status = engine.encode_rows(
                model,
                raw.address,
                starts.ctypes.data,
                len(chunk),
                ct.byref(cursor),
                boundaries.ctypes.data,
                output.ctypes.data,
                -1 if eos is None else eos,
            )
            if status == -1:
                row = cursor.value
                ids = tokenizer(chunk[row].as_py(), add_special_tokens=False, truncation=False)["input_ids"]
                if eos is not None:
                    ids.append(eos)
                start = int(boundaries[row])
                output[start : start + len(ids)] = ids
                boundaries[row + 1] = start + len(ids)
                cursor.value += 1
        ends = pa.array(boundaries)
        count = int(boundaries[-1])
        ids = pa.ListArray.from_arrays(ends, pa.array(output[:count]))
        return ids, boundaries[:-1][starts[1:] == starts[:-1]]

    workers = max(1, config.num_proc or 1)
    target = max(1, min(64 * 1024 * 1024, column.nbytes // (4 * workers)))
    chunks = []
    for chunk in column.chunks:
        if not len(chunk):
            continue
        starts = np.frombuffer(chunk.buffers()[1], dtype=np.int32, count=len(chunk) + 1, offset=4 * chunk.offset)
        lo = 0
        while lo < len(chunk):
            hi = min(len(chunk), max(lo + 1, int(starts.searchsorted(int(starts[lo]) + target))))
            if int(starts[hi]) - int(starts[lo]) + hi - lo > np.iinfo(np.int32).max:
                return None
            chunks.append(chunk.slice(lo, hi - lo))
            lo = hi
    with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        encoded = list(pool.map(encode_chunk, chunks))
    # Packed documents share an immutable all-ones mask. Only chunks with an
    # empty-document sentinel need private mask storage.
    ones = pa.array(np.ones(max(len(ids.values) for ids, _ in encoded), dtype=np.int8))
    batches = []
    for ids, rejected in encoded:
        count = len(ids.values)
        if rejected.size:
            values = np.ones(count, dtype=np.int8)
            values[rejected] = 0
            mask = pa.array(values)
        else:
            mask = ones.slice(0, count)
        masks = pa.ListArray.from_arrays(ids.offsets, mask)
        batches.append(pa.RecordBatch.from_arrays([ids, masks], names=["input_ids", "attention_mask"]))
    table = pa.Table.from_batches(batches)
    return Dataset(
        table,
        fingerprint=Hasher.hash((dataset._fingerprint, config.text_field, eos, tokenizer.fingerprint, "gemma-raw-v1")),
    )
