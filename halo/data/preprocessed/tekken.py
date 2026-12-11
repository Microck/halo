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
        # The merges array parses in up to three slices, a pool capped like every other at num_proc and the
        # CPUs this process may use.
        threads = max(1, min(3, config.num_proc or 1, len(os.sched_getaffinity(0))))
        model = pool.submit(_read_model, path, settings, extra, config.eos_token, compile_task, reader_task, threads)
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


def _read_model(path, settings, extra, configured_eos, compile_task, reader_task, threads):
    try:
        return _read_supported_model(path, settings, extra, configured_eos, compile_task, reader_task, threads)
    finally:
        compile_task.result()


_VOCAB_KEY = re.compile(rb'"vocab"\s*:\s*(\{)')
_MERGES_KEY = re.compile(rb'"merges"\s*:\s*(\[)')


def _find_table(state, key, pattern):
    """The same match as pattern.search(state), where every match starts with key. The merges key sits
    megabytes into the file; bytes.find reaches each candidate at memchr speed, where search tries the
    pattern at every byte."""
    at = state.find(key)
    while at >= 0:
        match = pattern.match(state, at)
        if match:
            return match
        at = state.find(key, at + 1)
    return None


def _read_supported_model(path, settings, extra, configured_eos, compile_task, reader_task, threads):
    state = (path / "tokenizer.json").read_bytes()
    vocab_start = _find_table(state, b'"vocab"', _VOCAB_KEY)
    merges_start = _find_table(state, b'"merges"', _MERGES_KEY)
    reader = reader_task.result()
    vocab, merges = _Strings(), _Strings()
    try:
        if reader is None or not vocab_start or not merges_start or len(state) > np.iinfo(np.int32).max:
            return None
        reader.read_strings.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(_Strings)]
        reader.read_merges.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(_Strings)]
        reader.release_strings.argtypes = [ct.POINTER(_Strings)]
        a, b = vocab_start.start(1), merges_start.start(1)
        # The two tables are independent; ctypes releases the GIL, so the merges parse beside the vocabulary.
        # read_merges builds the same Strings as read_strings(..., 1, ...) and accepts the same input.
        with ThreadPoolExecutor(max_workers=1) as side:
            merges_read = side.submit(reader.read_merges, state, len(state), b, threads, ct.byref(merges))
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
    lib.encode_blocks.argtypes = [ptr, ptr, ptr, ct.c_int, ct.c_int, ct.c_int]
    lib.encode_blocks.restype = None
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


# Mirrors Block in tekken-native.c.
_BLOCK = np.dtype([("text", "u8"), ("starts", "u8"), ("boundaries", "u8"), ("output", "u8"),
                   ("rows", "i4"), ("cursor", "i4"), ("status", "i4"), ("pad", "i4")])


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
    eos = tokenizer.eos_token_id if config.append_eos else None
    workers = max(1, config.num_proc or 1)

    # Each block is both a scheduling unit and the final Arrow list array.
    # Limit the number of small batches without letting a large chunk tie up
    # one worker at the end of the run.
    block_bytes = max(256 * 1024, column.nbytes // (workers * 8))
    spans = []
    base = row = 0
    for chunk in column.chunks:
        if not len(chunk):
            continue
        _, offsets, raw = chunk.buffers()
        starts = np.frombuffer(offsets, dtype=np.int32, count=len(chunk) + 1, offset=4 * chunk.offset)
        size = int(starts[-1]) - int(starts[0])
        if size + len(chunk) > np.iinfo(np.int32).max:
            return None
        cuts = np.searchsorted(starts, np.arange(int(starts[0]) + block_bytes, int(starts[-1]), block_bytes))
        lo = 0
        for hi in [*cuts.tolist(), len(chunk)]:
            if hi > lo:
                spans.append((chunk, raw, starts[lo : hi + 1], lo, base, row))
                base += int(starts[hi]) - int(starts[lo]) + hi - lo
                row += hi - lo + 1
                lo = hi

    output = np.empty(base, dtype=np.int32)
    boundaries = np.empty(row, dtype=np.int32)
    blocks = np.zeros(len(spans), dtype=_BLOCK)
    weights = []
    for i, (_, raw, starts, _, base, row) in enumerate(spans):
        rows = len(starts) - 1
        size = int(starts[-1]) - int(starts[0])
        boundaries[row] = 0
        blocks[i] = (raw.address, starts.ctypes.data, boundaries.ctypes.data + 4 * row,
                     output.ctypes.data + 4 * base, rows, 0, 0, 0)
        weights.append(-size)

    pending = np.argsort(weights, kind="stable").astype(np.int32)
    while len(pending):
        lib.encode_blocks(tables, blocks.ctypes.data, pending.ctypes.data, len(pending), workers, -1 if eos is None else eos)
        stopped = pending[blocks["status"][pending] != 0]
        for b in stopped:
            block = blocks[b]
            status = int(block["status"])
            if status <= -2:
                load_page(-status - 2)
                continue
            # The native encoder declined this row: encode it with the HF tokenizer.
            chunk, _, _, lo, base, row_start = spans[b]
            row = lo + int(block["cursor"])
            ids = tokenizer(chunk[row].as_py(), add_special_tokens=False, truncation=False)["input_ids"]
            if eos is not None:
                ids = ids + [eos]
            offset = row_start + int(block["cursor"])
            begin = int(boundaries[offset])
            output[base + begin : base + begin + len(ids)] = ids
            boundaries[offset + 1] = begin + len(ids)
            blocks["cursor"][b] += 1
        pending = stopped

    # Row offsets are already relative to the block's first token. Expose
    # those buffers directly, including when a block resumed after an HF row.
    out_buffer = pa.py_buffer(output)
    offset_buffer = pa.py_buffer(boundaries)
    arrays = []
    for _, _, starts, _, base, row in spans:
        rows = len(starts) - 1
        local = boundaries[row : row + rows + 1]
        arrays.append((rows, row, int(local[-1]), base, local[:-1][starts[1:] == starts[:-1]]))
    longest = max(tokens for _, _, tokens, _, _ in arrays)
    ones = pa.array(np.ones(longest, dtype=np.int8))
    batches = []
    for rows, lo, tokens, base, rejected in arrays:
        offsets = pa.Array.from_buffers(pa.int32(), rows + 1, [None, offset_buffer], offset=lo)
        values = pa.Array.from_buffers(pa.int32(), tokens, [None, out_buffer], offset=base)
        if rejected.size:
            flags = np.ones(tokens, dtype=np.int8)
            flags[rejected] = 0
            mask = pa.array(flags)
        else:
            mask = ones.slice(0, tokens)
        batches.append(pa.RecordBatch.from_arrays(
            [pa.ListArray.from_arrays(offsets, values), pa.ListArray.from_arrays(offsets, mask)],
            names=["input_ids", "attention_mask"]))
    table = pa.Table.from_batches(batches)
    return Dataset(
        table,
        fingerprint=Hasher.hash(
            (dataset._fingerprint, config.text_field, eos, tokenizer.fingerprint, "tekken-raw-v1")
        ),
    )
