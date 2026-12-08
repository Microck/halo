"""Packed tokenizer JSON tables, without materializing every merge as Python objects."""

import ctypes as ct
import json
from pathlib import Path
import re
import subprocess
import tempfile

import orjson


SOURCE = Path(__file__).with_name("tokenizer-json.c")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate tokenizer metadata key")
        result[key] = value
    return result


def parse_envelope(state, spans):
    """Prove that every packed table occupies its unique field in the model.

    The small scaffold is parsed strictly, including duplicate decoded keys.
    Each inserted marker must survive exactly once, in its model field; a
    decoy table or a user-supplied marker cannot impersonate the replacement.
    """
    markers = {name: "__halo_native_" + name + "__" for name, _, _ in spans}
    if len(markers) != len(spans) or markers.keys() - {"vocab", "merges"}:
        return None
    pieces, at = [], 0
    for name, start, end in spans:
        if not at <= start < end <= len(state):
            return None
        pieces.extend((state[at:start], orjson.dumps(markers[name])))
        at = end
    scaffold = b"".join((*pieces, state[at:]))
    try:
        # orjson also rejects nonfinite numbers, overflow exponents, invalid
        # UTF-8 and unpaired surrogate escapes accepted by stdlib json.
        orjson.loads(scaffold)
        spec = json.loads(scaffold, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError, RecursionError):
        return None
    if not isinstance(spec, dict) or not isinstance(spec.get("model"), dict):
        return None
    counts = dict.fromkeys(markers.values(), 0)
    pending = [spec]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, str) and value in counts:
            counts[value] += 1
    if any(counts[marker] != 1 or spec["model"].get(name) != marker for name, marker in markers.items()):
        return None
    return spec


class Strings(ct.Structure):
    _fields_ = [
        ("text", ct.c_void_p), ("offsets", ct.c_void_p),
        ("count", ct.c_int), ("capacity", ct.c_int), ("bytes", ct.c_int), ("end", ct.c_int),
    ]

    def word(self, index):
        if not isinstance(index, int) or not 0 <= index < self.count:
            return None
        offsets = (ct.c_int32 * (self.count + 1)).from_address(self.offsets)
        return ct.string_at(self.text + offsets[index], offsets[index + 1] - offsets[index]).decode("utf-8")


def configure_reader(lib):
    lib.read_strings.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(Strings)]
    lib.release_strings.argtypes = [ct.POINTER(Strings)]
    lib.release_strings.restype = None
    lib.find_string.argtypes = [ct.POINTER(Strings), ct.c_char_p, ct.c_int]
    return lib


def compile_reader(compiler):
    try:
        with tempfile.TemporaryDirectory() as folder:
            shared = Path(folder) / "tokenizer-json.so"
            built = subprocess.run(
                [compiler, "-O1", "-pipe", "-shared", "-fPIC", str(SOURCE),
                 "-o", str(shared)], capture_output=True,
            )
            if built.returncode:
                return None
            return configure_reader(ct.CDLL(str(shared)))
    except OSError:
        return None


class TokenizerJSON:
    """The reader owns both buffers until the native model has copied them."""

    def __init__(self, state, reader):
        self.state = state
        self.reader = reader
        self.vocab, self.merges = Strings(), Strings()
        self.merges_start = 0
        self.spec = None

    def __enter__(self):
        if self.reader is None or len(self.state) > 2**31 - 1:
            return self
        vocab = re.search(rb'"vocab"\s*:\s*(\{)', self.state)
        merges = re.search(rb'"merges"\s*:\s*(\[)', self.state)
        if not vocab or not merges:
            return self
        a, b = vocab.start(1), merges.start(1)
        self.merges_start = b
        try:
            if not self.reader.read_strings(self.state, len(self.state), a, 0, ct.byref(self.vocab)):
                return self
            if self.vocab.end > b:
                return self
            if not self.reader.read_strings(self.state, len(self.state), b, 1, ct.byref(self.merges)):
                return self
            self.spec = parse_envelope(self.state, (
                ("vocab", a, self.vocab.end), ("merges", b, self.merges.end),
            ))
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def find(self, word):
        if not isinstance(word, str):
            return -1
        encoded = word.encode("utf-8")
        return self.reader.find_string(ct.byref(self.vocab), encoded, len(encoded))

    def __exit__(self, *_):
        if self.reader is not None:
            self.reader.release_strings(ct.byref(self.vocab))
            self.reader.release_strings(ct.byref(self.merges))
