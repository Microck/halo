"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.data.pipeline.map_cache_key import carry_cache_key
from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape; a non-text part stays content-bearing, so is refused."""
    if not isinstance(content, list):
        return ""
    if any(part.get("type") != "text" for part in content):
        raise ValueError(f"Only text content can be blanked, got parts of type {[p.get('type') for p in content]}.")
    return [{**part, "text": ""} for part in content]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row: dict[str, Any], filter_field: str = "input_ids") -> bool:
    """A content-bearing ``filter_field`` and an ``attention_mask``, where present, that is not all zero."""
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def _valid_attention_masks(masks: pa.Array | pa.ChunkedArray) -> pa.BooleanArray | pa.ChunkedArray:
    """A missing mask passes. A present mask needs at least one nonzero child."""
    lengths = pc.fill_null(pc.list_value_length(masks), 0)
    # A nonzero first element proves that a row has attention. On unpadded packed
    # documents this reads one child per row instead of every token in the corpus.
    # One call covers every chunk, so the check costs no fixed overhead per chunk.
    if pc.min(lengths).as_py() and pc.all(pc.fill_null(pc.cast(pc.list_element(masks, 0), pa.bool_()), False)).as_py():
        return pc.greater(lengths, 0)
    if isinstance(masks, pa.ChunkedArray):
        return pa.chunked_array([_valid_attention_masks(chunk) for chunk in masks.chunks], type=pa.bool_())
    bits = pc.fill_null(pc.cast(pc.list_flatten(masks), pa.bool_()), False)
    if pc.all(bits).as_py():
        has_attention = pc.greater(lengths, 0)
    else:
        # Count set bits up to each list boundary. Flatten and lengths both exclude null lists,
        # including sliced lists with physical children behind a null.
        ends = pc.cumulative_sum(pc.cast(lengths, pa.int64()))
        counts = pa.concat_arrays([pa.array([0]), pc.cumulative_sum(pc.cast(bits, pa.int64()))])
        has_attention = pc.not_equal(pc.take(counts, ends), pc.take(counts, pc.subtract(ends, lengths)))
    return pc.or_(pc.is_null(masks), has_attention)


def select_valid_token_rows(dataset: Dataset) -> Dataset:
    """Apply the tokenized-row predicate to Arrow columns, preserving an all-valid dataset's storage and identity."""
    if not len(dataset):
        return dataset
    table = dataset.data
    if "input_ids" not in table.column_names or pa.types.is_null(table["input_ids"].type):
        return carry_cache_key(dataset, dataset.select([]), "valid-token-rows")
    valid = pc.fill_null(pc.greater(pc.list_value_length(table["input_ids"]), 0), False)
    if "attention_mask" in table.column_names:
        masks = table["attention_mask"]
        if not pa.types.is_null(masks.type):
            valid = pc.and_(valid, _valid_attention_masks(masks))
    # HF selections can reorder or repeat physical rows. Gather only validity bits before selecting logical rows.
    if dataset._indices is not None:
        valid = pc.take(valid, dataset._indices.column(0))
    if pc.all(valid).as_py():
        return dataset
    # HF interpolates positions against signed Arrow table offsets when the selected rows are contiguous.
    positions = pc.cast(pc.indices_nonzero(valid), pa.int64()).to_numpy()
    return carry_cache_key(dataset, dataset.select(positions), "valid-token-rows")


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
