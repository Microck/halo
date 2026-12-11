"""Read large flat string pages concurrently with a native Snappy decoder and preserve the Parquet schema."""

import ctypes as ct
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.pipeline.coordinated_map import resolve_map_num_proc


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
    with pa.memory_map(path) as source:
        buffer = source.read_buffer()
        try:
            lib = ct.CDLL(str(Path(__file__).with_name("harmony-cpu-x86_64.so")))
            lib.chunk_pages.argtypes = [ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p, ct.c_void_p]
            lib.chunk_pages.restype = ct.c_int64
            lib.decode_pages.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p,
                                         ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int]
            lib.decode_pages.restype = ct.c_int
            start = metadata.dictionary_page_offset if metadata.has_dictionary_page else metadata.data_page_offset
            prefix = ct.c_int64()
            args = (buffer.address, buffer.size, start, metadata.total_compressed_size, metadata.num_values)
            count = lib.chunk_pages(*args, None, ct.byref(prefix))
            if count < 2:
                # -1 is an unfamiliar chunk; one page has nothing to parallelize.
                return parquet.read()
            pages = np.empty((count, 4), dtype=np.int64)
            lib.chunk_pages(*args, pages.ctypes.data, ct.byref(prefix))
            prefix = prefix.value
            # Page k decompresses into its own region of one buffer and keeps the
            # compacted payload at the region's start; offsets are laid out alike.
            out_at = np.zeros(count, dtype=np.int64)
            np.cumsum(pages[:-1, 2], out=out_at[1:])
            offsets_at = np.zeros(count, dtype=np.int64)
            np.cumsum(pages[:-1, 3] + 1, out=offsets_at[1:])
            name = metadata.path_in_schema
            # The map worker count (HALO_DATASET_NUM_PROC on a preparation row) is the row's parallelism budget,
            # so the decoder never runs more threads than the encoder may.
            workers = min(count, len(os.sched_getaffinity(0)), resolve_map_num_proc(None))
            nullable = bool(parquet.schema.column(column).max_definition_level)
            others = [field.name for i, field in enumerate(parquet.schema_arrow) if i != column]
            with ThreadPoolExecutor(max_workers=min(2, workers)) as pool:
                # Arrow reads the other columns and the dictionary-encoded prefix
                # while the native call below decodes the PLAIN pages.
                def read_other_columns():
                    return pq.ParquetFile(pa.BufferReader(buffer)).read(columns=others, use_threads=False)

                def read_prefix():
                    reader = pq.ParquetFile(pa.BufferReader(buffer))
                    return next(reader.iter_batches(batch_size=prefix, columns=[name], use_threads=False)).column(0)

                remaining = pool.submit(read_other_columns) if others else None
                leading = pool.submit(read_prefix) if prefix else None
                out = pa.allocate_buffer(int(pages[:, 2].sum()))
                offsets = np.empty(int(pages[:, 3].sum()) + count, dtype=np.int32)
                used = np.empty(count, dtype=np.int64)
                if lib.decode_pages(buffer.address, pages.ctypes.data, count, nullable, out.address, out_at.ctypes.data,
                                    offsets.ctypes.data, offsets_at.ctypes.data, used.ctypes.data, workers):
                    raise ValueError("invalid page")
                offsets_buffer = pa.py_buffer(offsets)
                blocks = [leading.result()] if leading is not None else []
                for k in range(count):
                    n, at = int(pages[k, 3]), int(offsets_at[k])
                    blocks.append(pa.Array.from_buffers(
                        pa.string(), n, [None, offsets_buffer.slice(4 * at, 4 * (n + 1)), out.slice(int(out_at[k]), int(used[k]))]))
                rest = remaining.result() if remaining is not None else None
            arrays = []
            for i, field in enumerate(parquet.schema_arrow):
                arrays.append(
                    pa.chunked_array(blocks) if i == column else rest.column(field.name)
                )
            return pa.Table.from_arrays(arrays, schema=parquet.schema_arrow)
        except (OSError, ValueError, IndexError, KeyError, OverflowError, StopIteration, pa.ArrowInvalid):
            # Nulls, other encodings and unfamiliar page headers go through the ordinary Parquet reader.
            return parquet.read()
