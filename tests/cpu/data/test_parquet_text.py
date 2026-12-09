"""The parallel page decoder reproduces Arrow's reader on nullable PLAIN string pages."""

import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.preprocessed.parquet_text import _load_compactor, decode, pages


@pytest.mark.parametrize("pattern", ["none", "sparse", "dense", "null_pages"])
def test_nullable_pages_match_arrow(tmp_path, pattern):
    rng = random.Random(pattern)
    nulls = {
        "none": lambda i: False,
        "sparse": lambda i: rng.random() < 0.01,
        "dense": lambda i: rng.random() < 0.6,
        "null_pages": lambda i: 5000 <= i < 12000,
    }[pattern]
    text = [None if nulls(i) else "x" * rng.randrange(40) + str(i) for i in range(30000)]
    path = tmp_path / "text.parquet"
    pq.write_table(pa.table({"text": pa.array(text, pa.string())}), path, use_dictionary=False,
                   data_page_size=64 * 1024, compression="snappy")
    column = pq.ParquetFile(path).metadata.row_group(0).column(0)
    lib = _load_compactor()
    with pa.memory_map(str(path)) as source:
        raw = memoryview(source.read_buffer()).cast("B")
        prefix, spans = pages(raw, column)
        assert prefix == 0 and len(spans) > 1
        blocks = [decode(page, raw, True, lib) for page in spans]
    for block in blocks:
        block.validate(full=True)
    assert pa.chunked_array(blocks).equals(pq.read_table(path).column("text"))
