"""Encode packed raw-text rows directly between Arrow buffers for the Harmony BPE layout."""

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
from tokenizers import Regex, pre_tokenizers

_PATTERN = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_PRETOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": _PATTERN}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ],
}


def _compile_library(compiler, source, level):
    try:
        with tempfile.TemporaryDirectory() as folder:
            shared = Path(folder) / (source + ".so")
            filename = Path(__file__).with_name(source + ".c")
            command = [compiler, level, "-pipe", "-fPIC"]
            if source == "harmony-vocabulary":
                built = subprocess.run([*command, "-shared", "-fopenmp", str(filename), "-o", str(shared)], capture_output=True)
            else:
                # Segmentation and byte-pair encoding have independent object
                # files. Linking them preserves local calls to the piece encoder.
                def build_object(stem):
                    obj = Path(folder) / (stem + ".o")
                    run = subprocess.run([*command, "-c", str(filename.with_name(stem + ".c")), "-o", str(obj)], capture_output=True)
                    return obj if run.returncode == 0 else None

                with ThreadPoolExecutor(max_workers=2) as pool:
                    objects = list(pool.map(build_object, ("harmony-bpe", "harmony-pieces")))
                if None in objects:
                    return None
                built = subprocess.run([compiler, "-shared", *objects, "-o", str(shared)], capture_output=True)
            return ct.CDLL(str(shared)) if built.returncode == 0 else None
    except OSError:
        return None


class PackedHarmonyBPE:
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
            model[0][0].vocabulary.release_tables()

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
        ):
            return None
        path = Path(config.model_name_or_path)
        settings_path = path / "tokenizer_config.json"
        if not settings_path.is_file() or not (path / "tokenizer.json").is_file():
            return None
        settings = orjson.loads(settings_path.read_bytes())
        supported = {
            "added_tokens_decoder", "bos_token", "clean_up_tokenization_spaces", "eos_token",
            "extra_special_tokens", "model_input_names", "model_max_length", "pad_token", "tokenizer_class",
        }
        if (
            settings.keys() - supported
            or settings.get("tokenizer_class") != "PreTrainedTokenizerFast"
            or settings.get("extra_special_tokens")
            or (path / "added_tokens.json").exists()
        ):
            return None
        special_map = path / "special_tokens_map.json"
        if special_map.exists() and any(
            settings.get(key) != value for key, value in orjson.loads(special_map.read_bytes()).items()
        ):
            return None
        compiler = shutil.which("cc")
        if compiler is None:
            return None
        # Tokenizer construction and Parquet decoding are independent. Each
        # tokenizer owns its build; the first model consumer joins both workers.
        pool = ThreadPoolExecutor(max_workers=3)
        vocabulary = pool.submit(_compile_library, compiler, "harmony-vocabulary", "-O1")
        encoder = pool.submit(_compile_library, compiler, "harmony-bpe", "-O2")
        compile_task = (vocabulary, encoder)
        model = pool.submit(_read_model, path, settings, config.eos_token, compile_task, min(4, max(1, config.num_proc or 1)))
        pool.shutdown(wait=False)
        return cls(path, model, load_hf)


def _read_model(path, settings, configured_eos, compile_task, workers):
    try:
        return _read_supported_model(path, settings, configured_eos, compile_task, workers)
    finally:
        for task in compile_task:
            task.result()


def _read_supported_model(path, settings, configured_eos, compile_task, workers):
    state = (path / "tokenizer.json").read_bytes()
    # The fast-tokenizer serializer writes the merge pairs as its final array.
    # Only metadata needs Python objects. The native reader consumes both
    # complete collections and verifies the vocabulary IDs and merge order.
    section = re.search(rb'"merges"\s*:\s*(\[)', state)
    if section is None:
        return None
    start, stop = section.start(1), state.rfind(b"]") + 1
    vocab = re.compile(rb'"vocab"\s*:\s*(\{)').search(state, 0, section.start())
    vocab_end = state.rfind(b"}", 0, section.start()) + 1
    if vocab is None or vocab_end <= vocab.start(1) or stop <= start:
        return None
    try:
        spec = orjson.loads(state[:vocab.start(1)] + b"{}" + state[vocab_end:start] + b"[]" + state[stop:])
    except orjson.JSONDecodeError:
        return None
    if (
        spec.get("padding") is not None
        or spec.get("truncation") is not None
        or spec.get("normalizer") is not None
        or spec.get("pre_tokenizer") != _PRETOKENIZER
        or spec.get("model", {}).get("type") != "BPE"
        or spec["model"].get("merges") != []
        or spec["model"].get("vocab") != {}
    ):
        return None
    tokens = {t["content"]: t["id"] for t in spec["added_tokens"]}
    configured = [settings.get(k) for k in ("eos_token", "bos_token", "pad_token")]
    decoder = settings.get("added_tokens_decoder", {})
    if (
        len(tokens) != len(spec["added_tokens"])
        or any(not isinstance(token, str) or token not in tokens for token in configured)
        or decoder != {str(t["id"]): {k: v for k, v in t.items() if k != "id"} for t in spec["added_tokens"]}
    ):
        return None
    eos = configured_eos or settings["eos_token"]
    if eos not in tokens:
        return None
    raw = memoryview(state)
    tables = _prepare_tables(spec, raw[vocab.start(1):vocab_end], raw[start:stop], compile_task, workers)
    if tables is None:
        return None
    return tables, Hasher.hash_bytes(state), spec["added_tokens"][0]["id"] + len(tokens), tokens[eos]


def _prepare_tables(spec, symbols, merges, pending, workers):
    model = spec["model"]
    if (
        model["type"] != "BPE"
        or not model.get("ignore_merges")
        or model.get("dropout")
        or model.get("byte_fallback")
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or spec["post_processor"] is not None
        and spec["post_processor"]["type"] != "ByteLevel"
    ):
        return None
    added = spec["added_tokens"]
    if not added or any(
        t["id"] != added[0]["id"] + i
        or t["lstrip"]
        or t["rstrip"]
        or t["single_word"]
        or t["normalized"]
        or not t["content"]
        or not t["content"].startswith("<|")
        for i, t in enumerate(added)
    ):
        return None
    vocabulary = pending[0].result()
    if vocabulary is None:
        return None
    ptr = ct.c_void_p
    vocabulary.setup.argtypes = [ptr, ct.c_size_t, ct.c_int, ptr, ct.c_size_t, ct.c_int]
    symbol_bytes = pa.py_buffer(symbols)
    raw = pa.py_buffer(merges)
    status = vocabulary.setup(symbol_bytes.address, symbol_bytes.size, added[0]["id"], raw.address, raw.size, workers)
    lib = pending[1].result()
    if status or lib is None:
        vocabulary.release_tables()
        return None
    vocabulary.get_tables.restype = ptr
    lib.attach_tables.argtypes = [ptr]
    lib.attach_tables(vocabulary.get_tables())
    lib.vocabulary = vocabulary
    lib.set_page.argtypes = [ct.c_uint, ct.c_char_p, ct.c_char_p]
    lib.encode_rows.argtypes = [ptr, ptr, ct.c_int, ptr, ptr, ptr, ct.c_int]
    # Use the installed HF regex engine for Unicode properties, including codepoints whose class changed between releases.
    classes = [
        pre_tokenizers.Split(Regex("[^" + group + "]+"), "removed")
        for group in (r"\p{Lu}\p{Lt}", r"\p{Ll}", r"\p{Lm}\p{Lo}\p{M}", r"\p{L}", r"\p{N}", r"\s")
    ]
    # Fold contractions with the same Oniguruma version as the loaded tokenizer.
    # A Unicode character may match a whole suffix or one letter of a two-letter suffix.
    fold_groups = [
        (ord(alias), pre_tokenizers.Split(Regex("(?i:" + pattern + ")"), "removed", invert=True))
        for alias, pattern in (("s", "s|t|m|d|re|ve|ll"), ("r", "r|v"), ("e", "e"), ("l", "l"))
    ]
    known = set()
    lock = threading.Lock()

    def load_page(page):
        with lock:
            if page in known:
                return
            block = "".join(chr((page << 8) + i) for i in range(256))
            flags = bytearray(256)
            for i, split in enumerate(classes):
                for _, (a, b) in split.pre_tokenize_str(block):
                    for pos in range(a, b):
                        flags[pos] |= 1 << i
            folded = bytearray(256)
            isolated = "\0".join(block)
            for alias, group in fold_groups:
                for _, (a, _) in group.pre_tokenize_str(isolated):
                    folded[a // 2] = alias
            lib.set_page(page, bytes(flags), bytes(folded))
            known.add(page)

    # HF recognizes added tokens before pre-tokenization, taking the longest
    # match at each start. The model owns these structs and their UTF-8 bytes.
    class Marker(ct.Structure):
        _fields_ = [("text", ct.c_char_p), ("size", ct.c_int), ("id", ct.c_int)]

    markers = sorted(((t["content"].encode(), t["id"]) for t in added), key=lambda x: -len(x[0]))
    lib.markers = (Marker * len(markers))(*(Marker(text, len(text), token) for text, token in markers))
    lib.set_markers.argtypes = [ct.POINTER(Marker), ct.c_int]
    lib.set_markers(lib.markers, len(markers))
    return lib, load_page


def try_harmony_bpe(dataset, tokenizer, config):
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
    lib, load_page = native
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
            status = lib.encode_rows(
                raw.address,
                starts.ctypes.data,
                len(chunk),
                ct.byref(cursor),
                boundaries.ctypes.data,
                output.ctypes.data,
                -1 if eos is None else eos,
            )
            if status <= -2:
                load_page(-status - 2)
            elif status:
                row = cursor.value
                start = int(boundaries[row])
                ids = tokenizer(chunk[row].as_py(), add_special_tokens=False, truncation=False)["input_ids"]
                count = len(ids)
                output[start : start + count] = ids
                if eos is not None:
                    output[start + count] = eos
                    count += 1
                boundaries[row + 1] = start + count
                cursor.value += 1
        ends = pa.array(boundaries)
        count = int(boundaries[-1])
        ids = pa.ListArray.from_arrays(ends, pa.array(output[:count]))
        return ids, boundaries[:-1][starts[1:] == starts[:-1]]

    workers = max(1, config.num_proc or 1)
    target = max(1, min(64 * 1024 * 1024, column.nbytes // (12 * workers)))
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
        fingerprint=Hasher.hash(
            (dataset._fingerprint, config.text_field, eos, tokenizer.fingerprint, "harmony-bpe-v1")
        ),
    )
