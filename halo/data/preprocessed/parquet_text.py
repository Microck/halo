"""Read large flat string pages concurrently with Arrow's Snappy codec and preserve the Parquet schema."""

import ctypes as ct
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class Header:
    """Read integer fields of a Thrift Compact page header, skipping binary statistics."""

    def __init__(self, raw, start):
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
    pages = []
    prefix = 0
    while at < end:
        h = Header(raw, at)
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
        if n <= 0 or n > c.num_values or unpacked > 64 * 1024 * 1024:
            raise ValueError("unsupported page size")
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
    if nullable:
        levels = struct.unpack_from("<I", buf)[0]
        r = Header(buf, 4)
        total = 0
        while total < n:
            h = r.var()
            num = h >> 1
            if not num:
                raise ValueError("empty run")
            if h & 1:
                for _ in range(num):
                    bits = r.byte()
                    used = min(8, n - total)
                    if used <= 0 or (bits & ((1 << used) - 1)) != (1 << used) - 1:
                        raise ValueError("null")
                    total += used
            else:
                if r.byte() != 1:
                    raise ValueError("null")
                total += num
        if total != n or r.at != 4 + levels:
            raise ValueError("definition levels")
        i = r.at
    offsets = np.empty(n + 1, dtype=np.int32)
    used = lib.compact(out.address, len(buf), i, n, offsets.ctypes.data)
    if used < 0:
        raise ValueError("invalid byte array")
    return pa.Array.from_buffers(pa.string(), n, [None, pa.py_buffer(offsets), out.slice(0, used)])


def read_strings(path, parquet):
    # Row groups are independently decodable. Within one large group, parallelize complete PLAIN pages of the largest column.
    if (
        sys.byteorder != "little"
        or not hasattr(os, "sched_getaffinity")
        or parquet.num_row_groups != 1
        or len(parquet.schema_arrow) == 0
    ):
        return parquet.read()
    group = parquet.metadata.row_group(0)
    column = max(range(group.num_columns), key=lambda col: group.column(col).total_uncompressed_size)
    metadata = group.column(column)
    if (
        metadata.total_uncompressed_size < 32 * 1024 * 1024
        or metadata.compression != "SNAPPY"
        or parquet.schema.column(column).max_repetition_level
        or parquet.schema.column(column).max_definition_level > 1
    ):
        return parquet.read()
    compiler = shutil.which("cc")
    if not compiler:
        return parquet.read()
    with pa.memory_map(path) as source:
        raw = memoryview(source.read_buffer()).cast("B")
        try:
            with tempfile.TemporaryDirectory() as work:
                shared = Path(work) / "plain-bytes.so"
                command = [
                    compiler, "-O1", "-fPIC", "-shared", str(Path(__file__).with_name("parquet-text.c")),
                    "-o", str(shared),
                ]
                # Build the compactor while enumerating pages; no decoded bytes
                # depend on the compiler until their Arrow offsets are written.
                with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as build:
                    prefix, spans = pages(raw, metadata)
                    if len(spans) < 2 or build.wait():
                        return parquet.read()
                    lib = ct.CDLL(str(shared))
            lib.compact.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
            name = metadata.path_in_schema
            workers = min(len(spans), len(os.sched_getaffinity(0)), 16)
            nullable = bool(parquet.schema.column(column).max_definition_level)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # The dictionary prefix has its own Arrow reader. Decode it while
                # independent PLAIN pages are in flight, then restore page order.
                others = [field.name for i, field in enumerate(parquet.schema_arrow) if i != column]
                def read_other_columns():
                    reader = pq.ParquetFile(pa.BufferReader(raw))
                    return reader.read(columns=others, use_threads=False)
                remaining = pool.submit(read_other_columns) if others else None
                decoded = pool.map(lambda page: decode(page, raw, nullable, lib), spans)
                blocks = []
                if prefix:
                    reader = pq.ParquetFile(pa.BufferReader(raw))
                    blocks.append(next(reader.iter_batches(batch_size=prefix, columns=[name], use_threads=False)).column(0))
                blocks.extend(decoded)
                rest = remaining.result() if remaining is not None else None
            arrays = []
            for i, field in enumerate(parquet.schema_arrow):
                arrays.append(
                    pa.chunked_array(blocks) if i == column else rest.column(field.name)
                )
            return pa.Table.from_arrays(arrays, schema=parquet.schema_arrow)
        except (OSError, ValueError, IndexError, KeyError, OverflowError, StopIteration, struct.error, pa.ArrowInvalid):
            # Nulls, other encodings and unfamiliar page headers go through the ordinary Parquet reader.
            return parquet.read()
