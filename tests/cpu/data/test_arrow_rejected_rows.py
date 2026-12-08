"""Arrow rejection agrees with the row predicate and preserves the logical dataset view."""

import logging

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.map_cache_key import rank_stable_dataset_id, stamp_cache_key
from halo.data.pipeline.rejected_rows import is_valid_example, select_valid_token_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import _drop_rejected_rows


def _drop(dataset):
    return _drop_rejected_rows(
        dataset,
        PreprocessingConfig(model_name_or_path="offline"),
        "train",
        stage="tokenization",
        cause="a wrong field",
        context="the test split",
    )


@pytest.mark.parametrize("view", [None, [6, 2, 1, 2, 7, 0, 5, 3]])
def test_sliced_chunks_match_row_predicate(view):
    # Slices start inside child buffers. Chunk boundaries also differ between the two columns.
    ids = pa.array([[99], [1], [], None, [2], [3], [4], [5], [6], [99]])
    masks = pa.array(
        [[9], [0, None, -1], [1], None, [], [None, 0], [1, 0], None, [0], [9]], type=pa.large_list(pa.int8())
    )
    dataset = Dataset(
        pa.table(
            {
                "input_ids": pa.chunked_array([ids.slice(1, 3), ids.slice(4, 5)]),
                "attention_mask": pa.chunked_array([masks.slice(1, 5), masks.slice(6, 3)]),
                "seq_lengths": [[i] for i in range(8)],
            }
        )
    )
    if view is not None:
        dataset = dataset.select(view)
    expected = [row for row in dataset if is_valid_example(row)]
    stamp_cache_key(dataset, "mapped-split")
    actual = select_valid_token_rows(dataset)
    assert list(actual) == expected
    assert rank_stable_dataset_id(actual) != rank_stable_dataset_id(dataset)


@pytest.mark.parametrize("mask", [None, [None] * 3, [[1], [0, 1], [-1, 0]]])
def test_all_valid_preserves_dataset(mask):
    columns = {"input_ids": [[0], [1], [2]]}
    if mask is not None:
        columns["attention_mask"] = mask
    dataset = Dataset.from_dict(columns).select([2, 0, 2])
    assert select_valid_token_rows(dataset) is dataset


def test_empty_split_and_missing_ids():
    empty = Dataset.from_dict({"input_ids": []})
    assert _drop(empty) is empty
    with pytest.raises(ValueError, match=r"Every example.*train.*tokenization.*\(2 → 0\).*wrong field"):
        _drop(Dataset.from_dict({"attention_mask": [[1], None]}))


def test_rejection_count_uses_logical_rows(caplog):
    dataset = Dataset.from_dict({"input_ids": [[0], [], None], "attention_mask": [[1], [1], None]})
    with caplog.at_level(logging.INFO):
        actual = _drop(dataset.select([1, 0, 1, 2]))
    assert list(actual) == [dataset[0]]
    assert any(r.levelno == logging.WARNING and "3/4 examples (75.0%)" in r.message for r in caplog.records)


def test_all_zero_masks_raise():
    with pytest.raises(ValueError, match=r"\(3 → 0\)"):
        _drop(Dataset.from_dict({"input_ids": [[1]] * 3, "attention_mask": [[0, 0], [], [None]]}))


def test_null_list_with_physical_children():
    masks = pa.ListArray.from_arrays([0, 2, 4, 5], pa.array([1, 1, 0, 0, 1]), mask=pa.array([True, False, False]))
    dataset = Dataset(pa.table({"input_ids": [[1], [2], [3]], "attention_mask": masks}))
    assert list(select_valid_token_rows(dataset)) == [dataset[0], dataset[2]]


def test_fixed_size_boolean_masks():
    masks = pa.array([[False, False], [None, True], None], type=pa.list_(pa.bool_(), 2))
    dataset = Dataset(pa.table({"input_ids": [[1], [2], [3]], "attention_mask": masks}))
    assert list(select_valid_token_rows(dataset)) == [dataset[1], dataset[2]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
