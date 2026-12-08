"""Batched raw-text tokenization preserves document boundaries through the dataset map and packing."""

import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from scripts.benchmarks.reference.preparation import digest_rows
from tests.common.tiny_models import word_level_tokenizer

_TEXTS = [None, "", "   ", "a b", "a b c", "a b c a", "雪 🪼", "<eos>", "a " * 4097, "b"]


@pytest.mark.parametrize("append_eos,has_eos", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("truncate", [False, True])
def test_document_ids_and_masks(append_eos, has_eos, truncate):
    tokenizer = word_level_tokenizer(["a", "b", "c"])
    if not has_eos:
        tokenizer.eos_token = None
    texts = [*_TEXTS, 7, b"bytes"]
    batch = build_text_row_processor(tokenizer, 3, "body", append_eos, truncate, batched=True)
    rows = batch({"body": texts})
    for i, text in enumerate(texts):
        if not isinstance(text, str) or not text:
            assert (rows["input_ids"][i], rows["attention_mask"][i]) == ([0], [0])
            continue
        tokens = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        suffix = [tokenizer.eos_token_id] if append_eos and has_eos else []
        expected = (tokens[: 3 - len(suffix)] if truncate else tokens) + suffix
        assert rows["input_ids"][i] == expected
        assert rows["attention_mask"][i] == [1] * len(expected)


def test_missing_column_and_surrogate():
    tokenizer = word_level_tokenizer()
    batch = build_text_row_processor(tokenizer, 4, batched=True)
    assert batch({"other": ["x", "y"]}) == {"input_ids": [[0], [0]], "attention_mask": [[0], [0]]}
    scalar = build_text_row_processor(tokenizer, 4)
    text = "surrogate\ud800"
    try:
        expected = scalar({"text": text})
    except (UnicodeError, TypeError, ValueError) as error:
        with pytest.raises(type(error)):
            batch({"text": ["a", text, "z"]})
    else:
        actual = batch({"text": ["a", text, "z"]})
        assert {k: v[1] for k, v in actual.items()} == expected


@pytest.mark.parametrize("pack", [False, True])
def test_dataset_and_packed_digests(tmp_path, monkeypatch, pack):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = word_level_tokenizer(["a", "b", "c"])
    texts = [None] * 513 + _TEXTS * 60
    raw = Dataset.from_dict({"body": texts, "labels": list(range(len(texts)))})
    config = PreprocessingConfig(
        model_name_or_path="offline", mode="text", text_field="body", max_length=4, pack_sequences=pack, num_proc=2
    )
    actual = tokenize_dataset(raw, tokenizer, config)
    scalar = build_text_row_processor(tokenizer, 4, text_field="body", truncate=not pack)
    expected = raw.map(scalar, remove_columns=raw.column_names).filter(is_valid_example)
    assert actual.to_dict() == expected.to_dict()
    assert digest_rows(actual, ["input_ids", "attention_mask"]) == digest_rows(
        expected, ["input_ids", "attention_mask"]
    )
    if pack:
        actual = coordinated_pack(actual, 4, split="candidate", num_proc=2)
        expected = coordinated_pack(expected, 4, split="reference", num_proc=2)
        assert actual.to_dict() == expected.to_dict()
        assert digest_rows(actual, ["input_ids", "seq_lengths"]) == digest_rows(expected, ["input_ids", "seq_lengths"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
