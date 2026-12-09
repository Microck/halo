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
import pyarrow.compute as pc
from datasets import Dataset
from datasets.fingerprint import Hasher
import tokenizers
from tokenizers import Regex, pre_tokenizers

_PATTERN = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_PRETOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": _PATTERN}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ],
}


def _load_library():
    here = Path(__file__).parent
    try:
        return ct.CDLL(str(here / "harmony-cpu-x86_64.so"))
    except OSError:
        compiler = shutil.which("cc")
        if compiler is None:
            return None
        try:
            with tempfile.TemporaryDirectory() as work:
                so = Path(work) / "harmony.so"
                command = [compiler, "-O3", "-fPIC", "-shared", "-fopenmp",
                           str(here / "harmony-vocabulary.c"), str(here / "harmony-bpe.c"), "-o", str(so)]
                subprocess.run(command, check=True, capture_output=True)
                return ct.CDLL(str(so))
        except (OSError, subprocess.CalledProcessError):
            return None


class PackedHarmonyBPE:
    """The serialized fast tokenizer for packed text. Other tokenizer APIs use the original HF implementation."""

    def __init__(self, path, model, load_hf):
        self.name_or_path = str(path)
        self._model = model
        self._load_hf = load_hf
        self._hf = None
        self._lock = threading.Lock()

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
        pool = ThreadPoolExecutor(max_workers=1)
        # The model is read while the dataset loads on the same CPUs. Eight
        # threads finish it before the load does without crowding the load out.
        model = pool.submit(_read_supported_model, path, settings, config.eos_token, min(8, max(1, config.num_proc or 1)))
        pool.shutdown(wait=False)
        return cls(path, model, load_hf)


_MERGES = re.compile(rb'"merges"\s*:\s*(\[)')


def _merges_section(state):
    """The leftmost match of _MERGES in state, as _MERGES.search(state) finds it.

    Every match starts with the literal key, and bytes.find reaches each
    candidate several times faster than the regex scanner. Both hold the GIL,
    which the dataset read on the main thread is waiting for."""
    at = state.find(b'"merges"')
    while at >= 0:
        match = _MERGES.match(state, at)
        if match:
            return match
        at = state.find(b'"merges"', at + 1)
    return None


def _read_supported_model(path, settings, configured_eos, workers):
    state = (path / "tokenizer.json").read_bytes()
    # The fast-tokenizer serializer writes the merge pairs as its final array.
    # Only metadata needs Python objects. The native reader consumes both
    # complete collections and verifies the vocabulary IDs and merge order.
    section = _merges_section(state)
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
    tables = _prepare_tables(spec, raw[vocab.start(1):vocab_end], raw[start:stop], workers)
    if tables is None:
        return None
    return tables, Hasher.hash_bytes(state), spec["added_tokens"][0]["id"] + len(tokens), tokens[eos]


def _prepare_tables(spec, symbols, merges, workers):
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
    lib = _load_library()
    if lib is None:
        return None
    ptr = ct.c_void_p
    lib.create_tables.argtypes = [ptr, ct.c_size_t, ct.c_int, ptr, ct.c_size_t, ct.c_int]
    lib.create_tables.restype = ptr
    lib.release_tables.argtypes = [ptr]
    lib.release_tables.restype = None
    symbol_bytes = pa.py_buffer(symbols)
    raw = pa.py_buffer(merges)
    handle = lib.create_tables(symbol_bytes.address, symbol_bytes.size, added[0]["id"], raw.address, raw.size, workers)
    if not handle:
        return None
    tables = ptr(handle)
    weakref.finalize(tables, lib.release_tables, handle)
    lib.set_page.argtypes = [ptr, ct.c_uint, ct.c_char_p, ct.c_char_p]
    lib.set_page.restype = None
    lib.encode_rows.argtypes = [ptr, ptr, ptr, ptr, ct.c_int, ptr, ptr, ptr, ct.c_int]
    lib.worker_cache_size.restype = ct.c_size_t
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

    # scripts/generate-harmony-unicode.py derives the compiled pages with this same code.
    def derive(page):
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
        return bytes(flags), bytes(folded)

    def load_page(page):
        with lock:
            if page in known:
                return
            lib.set_page(tables, page, *derive(page))
            known.add(page)

    # HF recognizes added tokens before pre-tokenization, taking the longest
    # match at each start. The model owns these structs and their UTF-8 bytes.
    class Marker(ct.Structure):
        _fields_ = [("text", ct.c_char_p), ("size", ct.c_int), ("id", ct.c_int)]

    markers = sorted(((t["content"].encode(), t["id"]) for t in added), key=lambda x: -len(x[0]))
    lib.markers = (Marker * len(markers))(*(Marker(text, len(text), token) for text, token in markers))
    lib.set_markers.argtypes = [ptr, ct.POINTER(Marker), ct.c_int]
    lib.set_markers.restype = None
    lib.set_markers(tables, lib.markers, len(markers))
    # The library carries every page derived from one tokenizers release. Use them
    # only with that release, and confirm two of them against the loaded engine.
    # Any other release derives each page on first use, as above.
    lib.install_unicode.argtypes = [ptr, ct.c_char_p]
    lib.install_unicode.restype = ct.c_int
    lib.page_matches.argtypes = [ptr, ct.c_uint, ct.c_char_p, ct.c_char_p]
    lib.page_matches.restype = ct.c_int
    if lib.install_unicode(tables, ("tokenizers " + tokenizers.__version__).encode()):
        if not all(lib.page_matches(tables, page, *derive(page)) for page in (0x00, 0x20)):
            return None
    lib.encode_blocks.argtypes = [ptr, ptr, ptr, ct.c_int, ct.c_int, ct.c_int]
    lib.encode_blocks.restype = None
    lib.compact_chunks.argtypes = [ptr, ptr, ct.c_int, ptr, ct.c_int]
    lib.compact_chunks.restype = None
    return lib, tables, load_page


# Mirrors Block in harmony-bpe.c.
_BLOCK = np.dtype([("text", "u8"), ("starts", "u8"), ("boundaries", "u8"), ("output", "u8"),
                   ("rows", "i4"), ("cursor", "i4"), ("status", "i4"), ("pad", "i4")])
# Rows per block are chosen so that each holds about this much text. Small blocks
# keep the last thread's tail short; dynamic scheduling hands out the largest first.
_BLOCK_BYTES = 256 * 1024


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
    if column.type == pa.large_string():
        # 32-bit offsets cover any chunk under 2 GiB; larger chunks stay with Hugging Face.
        try:
            column = column.cast(pa.string())
        except (pa.ArrowInvalid, OverflowError):
            return None
    if column.type != pa.string():
        return None
    if column.null_count:
        # The Hugging Face row processor rejects null and empty text alike, so a null row
        # encodes exactly as an empty one.
        column = pc.fill_null(column, "")
    native = tokenizer.native
    if native is None:
        return None
    lib, tables, load_page = native
    eos = tokenizer.eos_token_id if config.append_eos else None
    workers = max(1, config.num_proc or 1)

    # Plan blocks over every non-empty chunk. A block's token region starts at its
    # first byte's offset plus its first row's index within the whole column.
    chunks, plans, weights, capacity, total_rows = [], [], [], 0, 0
    for chunk in column.chunks:
        if not len(chunk):
            continue
        _, offsets, raw = chunk.buffers()
        starts = np.frombuffer(offsets, dtype=np.int32, count=len(chunk) + 1, offset=4 * chunk.offset)
        size = int(starts[-1]) - int(starts[0])
        cuts = np.searchsorted(starts, int(starts[0]) + np.arange(1, size // _BLOCK_BYTES + 1) * _BLOCK_BYTES)
        cuts = np.unique(np.concatenate([[0], cuts[(cuts > 0) & (cuts < len(chunk))], [len(chunk)]]))
        if size + len(chunk) > np.iinfo(np.int32).max:
            return None
        chunks.append((chunk, starts, raw))
        weights.append(np.diff(starts[cuts]))
        plans.append((cuts, capacity, total_rows))
        capacity += size + len(chunk)
        total_rows += len(chunk)
    count = sum(len(cuts) - 1 for cuts, _, _ in plans)
    output = np.empty(capacity, dtype=np.int32)
    boundaries = np.empty(total_rows + count, dtype=np.int32)
    blocks = np.zeros(count, dtype=_BLOCK)
    first = np.empty(len(chunks) + 1, dtype=np.int32)
    at = 0
    for c, ((chunk, starts, raw), (cuts, base, row_base)) in enumerate(zip(chunks, plans)):
        first[c] = at
        lo, hi = cuts[:-1], cuts[1:]
        n = len(lo)
        span = blocks[at : at + n]
        span["text"] = raw.address
        span["starts"] = starts.ctypes.data + 4 * lo
        # Block k keeps rows + 1 offsets, so its slot is shifted by its global index.
        span["boundaries"] = boundaries.ctypes.data + 4 * (row_base + lo + at + np.arange(n))
        span["output"] = output.ctypes.data + 4 * (base + (starts[lo] - starts[0]) + lo)
        span["rows"] = hi - lo
        at += n
    first[-1] = at
    boundaries[(blocks["boundaries"] - boundaries.ctypes.data) // 4] = 0

    pending = np.argsort(-np.concatenate(weights), kind="stable").astype(np.int32)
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
            c = int(np.searchsorted(first, b, side="right")) - 1
            chunk, starts, _ = chunks[c]
            row = int((block["starts"] - starts.ctypes.data) // 4) + int(block["cursor"])
            ids = tokenizer(chunk[row].as_py(), add_special_tokens=False, truncation=False)["input_ids"]
            if eos is not None:
                ids = ids + [eos]
            local = np.ctypeslib.as_array(ct.cast(int(block["boundaries"]), ct.POINTER(ct.c_int32)), (int(block["rows"]) + 1,))
            values = np.ctypeslib.as_array(ct.cast(int(block["output"]), ct.POINTER(ct.c_int32)), (int(local[block["cursor"]]) + len(ids),))
            values[int(local[block["cursor"]]) :] = ids
            local[block["cursor"] + 1] = local[block["cursor"]] + len(ids)
            blocks["cursor"][b] += 1
        pending = stopped

    row_offsets = np.empty(total_rows + len(chunks), dtype=np.int32)
    pointers = np.empty(len(chunks), dtype=np.uint64)
    for c, (_, _, row_base) in enumerate(plans):
        pointers[c] = row_offsets.ctypes.data + 4 * (row_base + c)
    lib.compact_chunks(blocks.ctypes.data, first.ctypes.data, len(chunks), pointers.ctypes.data, workers)

    # Each chunk's tokens now start at its region's base. Packed documents share an
    # immutable all-ones mask; only chunks with an empty-document sentinel need private
    # mask storage.
    out_buffer = pa.py_buffer(output)
    offset_buffer = pa.py_buffer(row_offsets)
    arrays = []
    for c, ((chunk, starts, _), (_, base, row_base)) in enumerate(zip(chunks, plans)):
        rows = len(chunk)
        lo = row_base + c
        local = row_offsets[lo : lo + rows + 1]
        arrays.append((rows, lo, int(local[-1]), base, local[:-1][starts[1:] == starts[:-1]]))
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
            (dataset._fingerprint, config.text_field, eos, tokenizer.fingerprint, "harmony-bpe-v1")
        ),
    )
