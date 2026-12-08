"""Compare each Arrow token and mask with HF on adversarial text and a supplied Parquet corpus."""

import argparse
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.gemma import PackedGemma, try_gemma
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.parquet_text import read_strings


def verify(table, tokenizer, native, config):
    dataset = Dataset(table)
    converted = try_gemma(dataset, native, config)
    if converted is None:
        raise ValueError("Native tokenizer did not accept the input schema or tokenizer.")
    reference = build_text_row_processor(
        tokenizer, config.max_length, config.text_field, config.append_eos, False, batched=True
    )
    count = 0
    for start in range(0, len(dataset), 256):
        rows = dataset[start : start + 256]
        expected = reference(rows)
        actual = converted[start : start + 256]
        for index, (ids, mask, gold_ids, gold_mask) in enumerate(
            zip(
                actual["input_ids"],
                actual["attention_mask"],
                expected["input_ids"],
                expected["attention_mask"],
                strict=True,
            )
        ):
            if ids != gold_ids or mask != gold_mask:
                raise AssertionError(f"Row {start + index} differs from HF.")
            count += len(ids)
    return len(dataset), count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = PreprocessingConfig(
        model_name_or_path=str(args.model),
        mode="text",
        pack_sequences=True,
        text_field="text",
        append_eos=True,
        num_proc=args.workers,
    )
    native = PackedGemma.from_config(config, lambda: tokenizer)
    if native is None:
        raise ValueError("The supplied tokenizer does not have the Gemma layout.")
    adversarial = [
        "",
        " ",
        "\t" * 8192,
        "\r\n /\n",
        "0123456789٠١٢",
        "Ééǅ中🦣\u200d😀",
        "x" * 16384,
        "before<|turn>user\nhello<turn|>after",
        "▁▁a > </div> " + "9" * 999,
        *tokenizer.get_added_vocab(),
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "quote <|tool> 🙂"}], tokenize=False, add_generation_prompt=True
        ),
        "a\x00b",
    ]
    # Arrow string arrays enforce valid UTF-8 before either tokenizer sees the row.
    try:
        pa.array(["\ud800"], type=pa.string())
    except (UnicodeEncodeError, pa.ArrowInvalid):
        pass
    else:
        raise AssertionError("Expected Arrow to reject an unpaired surrogate.")
    print("adversarial rows and tokens", verify(pa.table({"text": adversarial}), tokenizer, native, config))
    raw = read_strings(str(args.sample), pq.ParquetFile(args.sample))
    if not raw.equals(pq.read_table(args.sample), check_metadata=True):
        raise AssertionError("Parallel Parquet decode differs from the Arrow reference.")
    print("corpus rows and tokens", verify(raw, tokenizer, native, config))
