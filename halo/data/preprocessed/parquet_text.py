"""Read large flat string pages concurrently with Arrow's Snappy codec and preserve the Parquet schema."""

import ctypes as ct
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


from halo.data.preprocessed.native_cpu import load_cpu_extension

_MIN_PARALLEL_BYTES = 32 * 1024 * 1024
# Each page costs about 0.1 ms of Python under the interpreter lock. Below about half a MiB per page that
# serial share outweighs the parallel decompression, and the Arrow reader is faster than any thread count.
_MIN_PARALLEL_PAGE_BYTES = 512 * 1024
_MAX_PAGE_BYTES = 64 * 1024 * 1024


class Header:
    """Read integer fields of a Thrift Compact page header, skipping binary statistics."""

    def __init__(self, raw, start):
        if start < 0 or start > len(raw):
            raise ValueError("header offset")
        self.raw = raw
        self.at = start

    def byte(self):
        n = self.raw[self.at]
        self.at += 1
        return n

    def var(self):
        value = 0
        for shift in range(0, 70, 7):
            b = self.byte()
            value |= (b & 127) << shift
            if b < 128:
                return value
        raise ValueError("varint")

    def integer(self):
        n = self.var()
        return (n >> 1) ^ -(n & 1)

    def fields(self, level=0):
        if level > 12:
            raise ValueError("header depth")
        fields = {}
        prev = 0
        while tag := self.byte():
            dt = tag & 15
            delta = tag >> 4
            prev = prev + delta if delta else self.integer()
            if dt in (4, 5, 6):
                fields[prev] = self.integer()
            elif dt == 12:
                fields[prev] = self.fields(level + 1)
            elif dt == 8:
                length = self.var()
                self.at += length
                if self.at > len(self.raw):
                    raise ValueError("header past end of file")
            elif dt in (1, 2):
                fields[prev] = dt == 1
            elif dt == 3:
                self.byte()
            else:
                raise ValueError("unsupported header type")
        return fields


def pages(raw, c):
    start = c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
    at = start
    end = start + c.total_compressed_size
    if start < 0 or end > len(raw) or end <= start:
        raise ValueError("column bounds")
    pages = []
    prefix = 0
    while at < end:
        h = Header(raw[:end], at)
        vals = h.fields()
        header_end = h.at
        typ = vals[1]
        unpacked = vals[2]
        size = vals[3]
        at = header_end + size
        if at > end or min(size, unpacked) <= 0:
            raise ValueError("page bounds")
        if typ == 2:
            continue
        if typ != 0:
            raise ValueError("not page v1")
        data = vals[5]
        n = data[1]
        if n <= 0 or n > c.num_values or unpacked > _MAX_PAGE_BYTES:
            raise ValueError("unsupported page size")
        if data.get(3) != 3 or data.get(4) != 3:
            raise ValueError("unsupported level encoding")
        if data[2] != 0:
            prefix += sum(p[3] for p in pages) + n
            pages = []
            continue
        pages.append((header_end, size, unpacked, n))
    if prefix + sum(p[3] for p in pages) != c.num_values:
        raise ValueError("column row count")
    return prefix, pages


def decode(page, raw, nullable, lib):
    start, size, unpacked, n = page
    out = pa.Codec("snappy").decompress(pa.py_buffer(raw[start : start + size]), unpacked)
    buf = memoryview(out).cast("B")
    i = 0
    valid = None
    if nullable:
        # Definition levels of width 1: RLE runs and bit-packed groups of eight, one bit per row.
        levels = struct.unpack_from("<I", buf)[0]
        if levels > len(buf) - 4:
            raise ValueError("definition level bounds")
        r = Header(buf, 4)
        runs = []
        total = 0
        while total < n:
            h = r.var()
            num = h >> 1
            if not num:
                raise ValueError("empty run")
            if h & 1:
                if r.at + num > 4 + levels:
                    raise ValueError("definition level bounds")
                bits = np.unpackbits(np.frombuffer(buf, np.uint8, num, r.at), bitorder="little")
                r.at += num
                used = min(8 * num, n - total)
                runs.append(bits[:used].astype(bool))
            else:
                level = r.byte()
                if level > 1:
                    raise ValueError("definition level")
                used = min(num, n - total)
                runs.append(np.full(used, bool(level)))
            total += used
        if r.at != 4 + levels:
            raise ValueError("definition levels")
        i = r.at
        valid = np.concatenate(runs)
        if valid.all():
            valid = None
    present = n if valid is None else int(np.count_nonzero(valid))
    # Even an empty non-null string needs its four-byte PLAIN length. Validate
    # the count before allocating offsets from an untrusted page header.
    if n < 0 or present > (len(buf) - i) // 4:
        raise ValueError("byte array row count")
    offsets = np.empty(present + 1, dtype=np.int32)
    # Decompression can run while the tiny compactor is still compiling.
    if isinstance(lib, Future):
        lib = lib.result()
    if lib is None:
        raise ValueError("native compactor unavailable")
    used = lib.compact(out.address, len(buf), i, present, offsets.ctypes.data)
    if used < 0:
        raise ValueError("invalid byte array")
    if valid is None:
        return pa.Array.from_buffers(pa.string(), n, [None, pa.py_buffer(offsets), out.slice(0, used)])
    # PLAIN pages hold only present values. A null row repeats the previous offset, as Arrow's reader writes it.
    offsets = offsets[np.concatenate(([0], np.cumsum(valid)))]
    bitmap = pa.py_buffer(np.packbits(valid, bitorder="little"))
    return pa.Array.from_buffers(
        pa.string(), n, [bitmap, pa.py_buffer(offsets), out.slice(0, used)], null_count=n - present
    )


def _load_compactor():
    lib = load_cpu_extension()
    if lib is None:
        compiler = shutil.which("cc")
        if compiler is None:
            return None
        lib = _compile_compactor(compiler)
    if lib is not None:
        lib.compact.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
    return lib


def _compile_compactor(compiler):
    with tempfile.TemporaryDirectory() as work:
        shared = Path(work) / "plain-bytes.so"
        compiled = subprocess.run(
            [compiler, "-O2", "-fPIC", "-shared", str(Path(__file__).with_name("parquet-text.c")), "-o", str(shared)],
            capture_output=True,
        )
        if compiled.returncode:
            return None
        return ct.CDLL(str(shared))


def _read_prefix(raw, name, prefix):
    reader = pq.ParquetFile(pa.BufferReader(raw))
    return next(reader.iter_batches(batch_size=prefix, columns=[name])).column(0)


def read_strings(path, parquet):
    # Row groups are independently decodable. Within one large group, parallelize complete PLAIN pages of the largest column.
    if (
        sys.byteorder != "little"
        or not hasattr(os, "sched_getaffinity")
        or parquet.num_row_groups != 1
        or len(parquet.schema_arrow) == 0
        or not all(pa.types.is_string(field.type) for field in parquet.schema_arrow)
    ):
        return parquet.read()
    group = parquet.metadata.row_group(0)
    if group.num_columns != len(parquet.schema_arrow):
        return parquet.read()
    column = max(range(group.num_columns), key=lambda col: group.column(col).total_uncompressed_size)
    metadata = group.column(column)
    if (
        metadata.total_uncompressed_size < _MIN_PARALLEL_BYTES
        or metadata.compression != "SNAPPY"
        or parquet.schema.column(column).max_repetition_level
        or parquet.schema.column(column).max_definition_level > 1
    ):
        return parquet.read()
    with pa.memory_map(os.fspath(path)) as source:
        raw = memoryview(source.read_buffer()).cast("B")
        try:
            prefix, spans = pages(raw, metadata)
            if len(spans) < 2 or metadata.total_uncompressed_size < _MIN_PARALLEL_PAGE_BYTES * len(spans):
                return parquet.read()
            name = metadata.path_in_schema
            blocks = []
            workers = max(1, min(len(spans), len(os.sched_getaffinity(0)), 16))
            nullable = bool(parquet.schema.column(column).max_definition_level)
            other_names = [field.name for i, field in enumerate(parquet.schema_arrow) if i != column]
            if workers == 1:
                lib = _load_compactor()
                if lib is None:
                    return parquet.read()
                if prefix:
                    blocks.append(_read_prefix(raw, name, prefix))
                blocks.extend(decode(page, raw, nullable, lib) for page in spans)
                other_columns = parquet.read(columns=other_names) if other_names else None
            else:
                with ThreadPoolExecutor(max_workers=workers + 1) as pool:
                    lib = pool.submit(_load_compactor)
                    first = pool.submit(_read_prefix, raw, name, prefix) if prefix else None
                    remaining = pool.submit(parquet.read, columns=other_names) if other_names else None
                    decoded = pool.map(lambda page: decode(page, raw, nullable, lib), spans)
                    if first is not None:
                        blocks.append(first.result())
                    for block in decoded:
                        blocks.append(block)
                    other_columns = remaining.result() if remaining is not None else None
            arrays = []
            for i, field in enumerate(parquet.schema_arrow):
                arrays.append(
                    pa.chunked_array(blocks) if i == column else other_columns.column(field.name)
                )
            return pa.Table.from_arrays(arrays, schema=parquet.schema_arrow)
        except (
            ValueError, IndexError, KeyError, OverflowError, StopIteration, struct.error,
            OSError, pa.ArrowInvalid, pa.ArrowNotImplementedError,
        ):
            # Other encodings and unfamiliar page headers go through the ordinary Parquet reader.
            return parquet.read()
