"""Encode packed raw-text rows directly between Arrow buffers for the Tekken BPE layout."""

import ctypes as ct
import os
import re
import shutil
import subprocess
import tempfile
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.compute as pc
import tokenizers
from datasets import Dataset
from datasets.fingerprint import Hasher
from tokenizers import Regex, pre_tokenizers

from halo.data.preprocessed.native_cpu import load_cpu_extension
from halo.data.preprocessed.native_json import parse_envelope

_PATTERN = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_PRETOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": _PATTERN}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ],
}


def _compile_library(compiler, source="tekken-native.c", optimization="-O2"):
    try:
        with tempfile.TemporaryDirectory() as folder:
            shared = Path(folder) / "tekken.so"
            built = subprocess.run(
                [
                    compiler,
                    optimization,
                    "-pthread",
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
    except OSError:
        return None


class PackedTekken:
    """The serialized fast tokenizer for packed text. Other tokenizer APIs use the original HF implementation."""

    def __init__(self, path, model, load_hf):
        self.name_or_path = str(path)
        self._model = model
        self._load_hf = load_hf
        self._hf = None
        self._lock = threading.Lock()

    def _native_model(self):
        # Building the native fast path must never make the HF fallback unusable.
        try:
            return self._model.result()
        except Exception:
            return None

    @property
    def native(self):
        model = self._native_model()
        return model[0] if model is not None else None

    @property
    def fingerprint(self):
        model = self._native_model()
        return model[1] if model is not None else Hasher.hash(self.hf)

    @property
    def eos_token_id(self):
        model = self._native_model()
        return model[3] if model is not None else self.hf.eos_token_id

    @property
    def hf(self):
        self._native_model()
        with self._lock:
            if self._hf is None:
                self._hf = self._load_hf()
            return self._hf

    def __getattr__(self, name):
        return getattr(self.hf, name)

    def __call__(self, *args, **kwargs):
        return self.hf(*args, **kwargs)

    def __len__(self):
        model = self._native_model()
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
        try:
            settings = orjson.loads(settings_path.read_bytes())
        except (OSError, ValueError):
            return None
        if not isinstance(settings, dict) or (path / "added_tokens.json").exists():
            return None
        extra = _configured_extra_tokens(path, settings)
        prebuilt = load_cpu_extension()
        compiler = shutil.which("cc") if prebuilt is None else None
        if (prebuilt is None and compiler is None) or extra is None:
            return None
        # Tokenizer construction and Parquet decoding are independent. Each
        # tokenizer owns its build; the first model consumer joins both workers.
        pool = ThreadPoolExecutor(max_workers=3)
        if prebuilt is None:
            reader_task = pool.submit(_compile_library, compiler, "tekken-tables.c", "-O1")
            compile_task = pool.submit(_compile_library, compiler, "tekken-native.c", "-O2")
        else:
            reader_task = compile_task = Future()
            reader_task.set_result(prebuilt)
        model = pool.submit(_read_model, path, settings, extra, config.eos_token, compile_task, reader_task)
        pool.shutdown(wait=False)
        return cls(path, model, load_hf)


# The settings transformers reads beside tokenizer.json. Each supported layout
# leaves the serialized fast tokenizer's encoding unchanged.
_TOKENIZERS_BACKEND = {
    "backend", "bos_token", "eos_token", "extra_special_tokens", "model_max_length",
    "pad_token", "processor_class", "tokenizer_class", "unk_token",
}
_FAST_TOKENIZER = {
    "add_bos_token", "add_eos_token", "add_prefix_space", "added_tokens_decoder", "bos_token",
    "chat_template", "clean_up_tokenization_spaces", "eos_token", "extra_special_tokens",
    "model_input_names", "model_max_length", "pad_token", "tokenizer_class", "unk_token",
}
_ROLES = ("bos_token", "eos_token", "pad_token", "unk_token")
_TOKEN_FLAGS = ("lstrip", "rstrip", "normalized", "single_word")


def _configured_extra_tokens(path, settings):
    """Return the extra special tokens a supported settings layout names, or None.

    Mistral Small 4 uses the TokenizersBackend layout with all 1,000 control
    tokens listed. Nemotron 3.5 ships the same Tekken BPE as a
    PreTrainedTokenizerFast: its special-token map only names the four roles,
    and _read_supported_model checks that added_tokens_decoder repeats the
    serialized added tokens, so transformers adds or changes no token.
    """
    kind = settings.get("tokenizer_class")
    if kind == "TokenizersBackend":
        extra = settings.get("extra_special_tokens")
        if (
            settings.keys() - _TOKENIZERS_BACKEND
            or settings.get("backend") != "tokenizers"
            or (path / "special_tokens_map.json").exists()
            or not isinstance(extra, list)
            or len(extra) != 1000
        ):
            return None
        return extra
    if (
        kind != "PreTrainedTokenizerFast"
        or settings.keys() - _FAST_TOKENIZER
        or settings.get("extra_special_tokens", {}) != {}
        or not isinstance(settings.get("added_tokens_decoder"), dict)
        # Raw text mode never adds template tokens, but a prefix space would
        # rewrite the pre-tokenizer. Require the stored defaults.
        or any(settings.get(key, False) is not False for key in ("add_bos_token", "add_eos_token", "add_prefix_space"))
    ):
        return None
    roles = path / "special_tokens_map.json"
    if roles.exists():
        try:
            mapped = orjson.loads(roles.read_bytes())
        except (OSError, ValueError):
            return None
        if not isinstance(mapped, dict) or mapped.keys() - set(_ROLES):
            return None
        for role, token in mapped.items():
            if isinstance(token, dict):
                if token.keys() - {"content", *_TOKEN_FLAGS} or any(token.get(flag, False) for flag in _TOKEN_FLAGS):
                    return None
                token = token.get("content")
            if token != settings.get(role):
                return None
    return []


class _Strings(ct.Structure):
    _fields_ = [
        ("text", ct.c_void_p), ("offsets", ct.c_void_p),
        ("count", ct.c_int), ("capacity", ct.c_int),
        ("bytes", ct.c_int), ("end", ct.c_int),
    ]


def _read_model(path, settings, extra, configured_eos, compile_task, reader_task):
    try:
        return _read_supported_model(path, settings, extra, configured_eos, compile_task, reader_task)
    finally:
        compile_task.result()


def _read_supported_model(path, settings, extra, configured_eos, compile_task, reader_task):
    state = (path / "tokenizer.json").read_bytes()
    vocab_start = re.search(rb'"vocab"\s*:\s*(\{)', state)
    merges_start = re.search(rb'"merges"\s*:\s*(\[)', state)
    reader = reader_task.result()
    vocab, merges = _Strings(), _Strings()
    try:
        if reader is None or not vocab_start or not merges_start or len(state) > np.iinfo(np.int32).max:
            return None
        reader.read_strings.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(_Strings)]
        reader.release_strings.argtypes = [ct.POINTER(_Strings)]
        a, b = vocab_start.start(1), merges_start.start(1)
        # The two tables are independent; ctypes releases the GIL, so the merges parse beside the vocabulary.
        with ThreadPoolExecutor(max_workers=1) as side:
            merges_read = side.submit(reader.read_strings, state, len(state), b, 1, ct.byref(merges))
            vocab_read = reader.read_strings(state, len(state), a, 0, ct.byref(vocab))
            if not merges_read.result() or not vocab_read or vocab.end > b:
                return None
        # Parse only the envelope in Python; the native reader verified the two
        # large tables, their IDs, closing delimiters and supported escapes.
        spec = parse_envelope(state, (("vocab", a, vocab.end), ("merges", b, merges.end)))
        if spec is None:
            return None
        if (
            spec.get("padding") is not None
            or spec.get("truncation") is not None
            or spec.get("normalizer") is not None
            or spec.get("pre_tokenizer") != _PRETOKENIZER
            or spec.get("model", {}).get("type") != "BPE"
        ):
            return None
        tokens = {t["content"]: t["id"] for t in spec["added_tokens"]}
        configured = [settings.get(k) for k in _ROLES] + extra
        if len(tokens) != len(spec["added_tokens"]) or any(
            not isinstance(token, str) or token not in tokens for token in configured
        ):
            return None
        decoder = settings.get("added_tokens_decoder")
        if decoder is not None and decoder != {
            str(t["id"]): {k: t[k] for k in ("content", "special", *_TOKEN_FLAGS)} for t in spec["added_tokens"]
        }:
            return None
        eos = settings["eos_token"] if configured_eos is None else configured_eos
        if eos not in tokens:
            return None
        tables = _prepare_tables(spec, compile_task, vocab, merges, reader)
        if tables is None:
            return None
        return tables, Hasher.hash_bytes(state), vocab.count, tokens[eos]
    finally:
        if reader is not None:
            reader.release_strings(ct.byref(vocab))
            reader.release_strings(ct.byref(merges))


def _prepare_tables(spec, pending, vocab, merges, reader):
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
        t["id"] != i
        or t["lstrip"]
        or t["rstrip"]
        or t["single_word"]
        or t["normalized"]
        or not t["content"]
        or t["content"][0] not in "<["
        or t["content"][-1] not in ">]"
        for i, t in enumerate(added)
    ):
        return None
    first = len(added)
    if first != 1000:
        return None
    if vocab.count < first + 256:
        return None
    # The first 1000 ordinary vocabulary IDs also hold the added tokens. Check
    # their spelling before interpreting the remaining IDs as the byte alphabet.
    offsets = (ct.c_int32 * (first + 1)).from_address(vocab.offsets)
    expected_offsets = [0]
    contents = []
    for token in added:
        content = token["content"].encode("utf-8")
        contents.append(content)
        expected_offsets.append(expected_offsets[-1] + len(content))
    if list(offsets) != expected_offsets or ct.string_at(vocab.text, offsets[first]) != b"".join(contents):
        return None
    ptr = ct.c_void_p
    lib = pending.result()
    if lib is None:
        return None
    reader.build_tables.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ptr, ptr, ct.c_int]
    reader.build_tables.restype = ptr
    reader.release_tables.argtypes = [ptr]
    reader.release_tables.restype = None
    address = reader.build_tables(
        vocab.text, vocab.offsets, vocab.count, first, merges.text, merges.offsets, merges.count // 2
    )
    if not address:
        return None
    tables = ct.c_void_p(address)
    weakref.finalize(tables, reader.release_tables, address)
    lib.set_page.argtypes = [ptr, ct.c_uint, ct.c_char_p]
    lib.set_page.restype = None
    lib.worker_cache_size.restype = ct.c_size_t
    lib.encode_rows.argtypes = [ptr, ptr, ptr, ptr, ct.c_int, ptr, ptr, ptr, ct.c_int]
    # tekken-unicode.c holds every page as the HF regex engine of one tokenizers release classifies it
    # (scripts/build-tekken-unicode.py). Under that release it replaces the per-page classification below.
    built_from = ct.string_at(ct.addressof(ct.c_char.in_dll(lib, "tekken_unicode_version"))).decode()
    if built_from == tokenizers.__version__:
        lib.load_unicode.argtypes = [ptr]
        lib.load_unicode.restype = None
        lib.load_unicode(tables)
    # Use the installed HF regex engine for Unicode properties, including codepoints whose class changed between releases.
    classes = [
        pre_tokenizers.Split(Regex("[^" + group + "]+"), "removed")
        for group in (r"\p{Lu}\p{Lt}", r"\p{Ll}", r"\p{Lm}\p{Lo}\p{M}", r"\p{L}", r"\p{N}", r"\s")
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
            lib.set_page(tables, page, bytes(flags))
            known.add(page)

    return lib, load_page, tables


def try_tekken(dataset, tokenizer, config):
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
    # The HF row map rejects a null document exactly as it rejects an empty one, so nulls encode as empty text.
    # 64-bit offsets narrow to 32 bits when the text fits; otherwise HF encodes the column.
    if column.type == pa.large_string():
        try:
            column = column.cast(pa.string())
        except pa.ArrowInvalid:
            return None
    if column.type != pa.string():
        return None
    if column.null_count:
        column = pc.fill_null(column, "")
    native = tokenizer.native
    if native is None:
        return None
    lib, load_page, tables = native
    worker = threading.local()
    cache_size = lib.worker_cache_size()
    eos = tokenizer.eos_token_id if config.append_eos else None

    def encode_chunk(chunk):
        if not hasattr(worker, "cache"):
            worker.cache = ct.create_string_buffer(cache_size)
        _, offsets, raw = chunk.buffers()
        starts = np.frombuffer(offsets, dtype=np.int32, count=len(chunk) + 1, offset=4 * chunk.offset)
        capacity = int(starts[-1]) - int(starts[0]) + len(chunk)
        output = np.empty(capacity, dtype=np.int32)
        boundaries = np.empty(len(chunk) + 1, dtype=np.int32)
        boundaries[0] = 0
        cursor = ct.c_int()
        while cursor.value < len(chunk):
            status = lib.encode_rows(
                tables, worker.cache,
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
            elif status == -1:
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
    # Guided sizes: each chunk takes a 1/workers share of the bytes still unassigned, so chunks shrink toward the
    # end and the last round leaves no worker idle behind one large chunk. Workers take chunks in list order.
    pages = [
        (chunk, np.frombuffer(chunk.buffers()[1], dtype=np.int32, count=len(chunk) + 1, offset=4 * chunk.offset))
        for chunk in column.chunks
        if len(chunk)
    ]
    remaining = sum(int(starts[-1]) - int(starts[0]) for _, starts in pages)
    chunks = []
    for chunk, starts in pages:
        lo = 0
        while lo < len(chunk):
            target = min(64 * 1024 * 1024, max(1024 * 1024, remaining // workers))
            hi = min(len(chunk), max(lo + 1, int(starts.searchsorted(int(starts[lo]) + target))))
            remaining -= int(starts[hi]) - int(starts[lo])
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
            (dataset._fingerprint, config.text_field, eos, tokenizer.fingerprint, "tekken-raw-v1")
        ),
    )
